"""Trial metrics, grouped summaries, and factor rankings."""

from __future__ import annotations

import json
from statistics import NormalDist

import numpy as np
import pandas as pd

from spatial_sync.observability import ObservabilityResult
from spatial_sync.optimizer import CalibrationResult
from spatial_sync.simulation import Dataset
from spatial_sync.transforms import Extrinsic, rotation_component_error_deg, rotation_error_deg


def residual_rmse_mm(values_m: np.ndarray) -> float:
    if len(values_m) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(values_m))) * 1000.0)


def trial_metrics_row(
    experiment: str,
    factor: str,
    level: object,
    trial: int,
    seed: int,
    dataset: Dataset,
    calibration: CalibrationResult,
    observability: ObservabilityResult,
) -> dict:
    truth = dataset.true_extrinsic
    estimated = calibration.estimated_extrinsic
    initial = Extrinsic.from_vector(calibration.initial_x)
    rot_err = rotation_error_deg(estimated.rotation, truth.rotation)
    init_rot_err = rotation_error_deg(initial.rotation, truth.rotation)
    trans_error = estimated.translation_m - truth.translation_m
    init_trans_error = initial.translation_m - truth.translation_m
    comp_rot = rotation_component_error_deg(estimated.rotation, truth.rotation)
    geometry_degenerate = bool(dataset.scene.plane_count == 1 and dataset.scene.sphere_count == 0)
    degenerate = bool(observability.degenerate or geometry_degenerate)
    success = bool(calibration.optimizer_success and not degenerate)
    message = calibration.message
    if observability.degenerate:
        message = f"{message}; observability={observability.message}"
    if geometry_degenerate:
        message = f"{message}; geometry=single_plane_control"
    return {
        "experiment": experiment,
        "factor": factor,
        "level": level,
        "trial": int(trial),
        "seed": int(seed),
        "scene": dataset.scene.name,
        "scanner_horizontal_interval_deg": dataset.scanner.horizontal_interval_deg,
        "scanner_vertical_interval_deg": dataset.scanner.vertical_interval_deg,
        "natural_ray_count": dataset.natural_ray_count,
        "natural_hit_count": dataset.natural_hit_count,
        "retained_point_count": dataset.retained_point_count,
        "hit_rate": dataset.hit_rate,
        "target_coverage": dataset.target_coverage,
        "invalid_range_count": dataset.invalid_range_count,
        "occluded_intersection_count": dataset.occluded_intersection_count,
        "empirical_avg_position_std_mm": dataset.empirical_avg_position_std_m * 1000.0,
        "empirical_avg_attitude_std_deg": dataset.empirical_avg_attitude_std_deg,
        "success": success,
        "optimizer_success": bool(calibration.optimizer_success),
        "degenerate": degenerate,
        "full_rank": bool(observability.rank >= 6),
        "rotation_error_deg": rot_err,
        "translation_error_mm": float(np.linalg.norm(trans_error) * 1000.0),
        "roll_error_deg": float(comp_rot[0]),
        "pitch_error_deg": float(comp_rot[1]),
        "yaw_error_deg": float(comp_rot[2]),
        "tx_error_mm": float(trans_error[0] * 1000.0),
        "ty_error_mm": float(trans_error[1] * 1000.0),
        "tz_error_mm": float(trans_error[2] * 1000.0),
        "residual_rmse_mm": residual_rmse_mm(calibration.final_residuals_m),
        "initial_residual_rmse_mm": residual_rmse_mm(calibration.initial_residuals_m),
        "initial_rotation_error_deg": init_rot_err,
        "initial_translation_error_mm": float(np.linalg.norm(init_trans_error) * 1000.0),
        "jacobian_rank": int(observability.rank),
        "condition_number": float(observability.condition_number),
        "scaled_condition_number": float(observability.scaled_condition_number),
        "min_singular_value": float(observability.min_singular_value),
        "scaled_min_singular_value": float(observability.scaled_min_singular_value),
        "min_information_eigenvalue": float(observability.min_information_eigenvalue),
        "runtime_s": float(calibration.runtime_s),
        "nfev": int(calibration.nfev),
        "optimizer_status": int(calibration.status),
        "optimizer_cost": float(calibration.cost),
        "optimizer_optimality": _finite(calibration.optimality),
        "message": message,
        "estimated_rotvec_x": float(calibration.final_x[0]),
        "estimated_rotvec_y": float(calibration.final_x[1]),
        "estimated_rotvec_z": float(calibration.final_x[2]),
        "estimated_tx_m": float(calibration.final_x[3]),
        "estimated_ty_m": float(calibration.final_x[4]),
        "estimated_tz_m": float(calibration.final_x[5]),
        "initial_rotvec_x": float(calibration.initial_x[0]),
        "initial_rotvec_y": float(calibration.initial_x[1]),
        "initial_rotvec_z": float(calibration.initial_x[2]),
        "initial_tx_m": float(calibration.initial_x[3]),
        "initial_ty_m": float(calibration.initial_x[4]),
        "initial_tz_m": float(calibration.initial_x[5]),
        "singular_values": json.dumps([float(v) for v in observability.singular_values]),
        "scaled_singular_values": json.dumps([float(v) for v in observability.scaled_singular_values]),
        "information_eigenvalues": json.dumps([float(v) for v in observability.information_eigenvalues]),
    }


def summarize_trials(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = trials.groupby(["experiment", "factor", "level"], sort=False, dropna=False)
    metrics = [
        "rotation_error_deg",
        "translation_error_mm",
        "roll_error_deg",
        "pitch_error_deg",
        "yaw_error_deg",
        "tx_error_mm",
        "ty_error_mm",
        "tz_error_mm",
        "residual_rmse_mm",
        "natural_hit_count",
        "retained_point_count",
        "target_coverage",
        "scaled_condition_number",
        "scaled_min_singular_value",
    ]
    for (experiment, factor, level), group in grouped:
        row = {
            "experiment": experiment,
            "factor": factor,
            "level": level,
            "trial_count": int(len(group)),
            "successful_trial_count": int(group["success"].sum()),
            "failed_trial_count": int((~group["success"]).sum()),
            "failure_rate": float((~group["success"]).mean()),
            "degeneracy_rate": float(group["degenerate"].mean()),
            "optimizer_success_rate": float(group["optimizer_success"].mean()),
        }
        for metric in metrics:
            values = group[metric].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
            row.update(_stats(values, metric))
        rows.append(row)
    return pd.DataFrame(rows)


def rank_factors(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    ranking_metrics = [
        "rotation_error_deg_median",
        "translation_error_mm_median",
        "rotation_error_deg_std",
        "translation_error_mm_std",
        "failure_rate",
        "scaled_condition_number_median",
    ]
    for experiment, group in summary.groupby("experiment", sort=False):
        for metric in ranking_metrics:
            if metric not in group:
                continue
            values = group[metric].astype(float)
            baseline = float(values.iloc[0])
            if metric == "failure_rate":
                effect = float(np.max(np.abs(values - baseline)))
            else:
                floor = 1.0e-12 if "deg" in metric else 1.0e-9
                effect = float(np.max(np.abs(values - baseline)) / max(abs(baseline), floor))
            rows.append({"experiment": experiment, "metric": metric, "effect_size": effect})
    return pd.DataFrame(rows).sort_values("effect_size", ascending=False) if rows else pd.DataFrame()


def _stats(values: pd.Series, prefix: str) -> dict:
    if values.empty:
        return {f"{prefix}_{name}": 0.0 for name in _STAT_NAMES}
    arr = values.to_numpy(dtype=float)
    q25 = float(np.percentile(arr, 25))
    q75 = float(np.percentile(arr, 75))
    std = float(np.std(arr, ddof=0))
    ci = _ci95(arr)
    return {
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_std": std,
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_iqr": q75 - q25,
        f"{prefix}_min": float(np.min(arr)),
        f"{prefix}_max": float(np.max(arr)),
        f"{prefix}_p2_5": float(np.percentile(arr, 2.5)),
        f"{prefix}_p5": float(np.percentile(arr, 5)),
        f"{prefix}_p25": q25,
        f"{prefix}_p75": q75,
        f"{prefix}_p95": float(np.percentile(arr, 95)),
        f"{prefix}_p97_5": float(np.percentile(arr, 97.5)),
        f"{prefix}_ci95_low": ci[0],
        f"{prefix}_ci95_high": ci[1],
    }


def _ci95(values: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, mean
    half = NormalDist().inv_cdf(0.975) * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    return mean - half, mean + half


def _finite(value: float) -> float:
    return float(value) if np.isfinite(value) else 1.0e30


_STAT_NAMES = [
    "mean",
    "std",
    "median",
    "iqr",
    "min",
    "max",
    "p2_5",
    "p5",
    "p25",
    "p75",
    "p95",
    "p97_5",
    "ci95_low",
    "ci95_high",
]
