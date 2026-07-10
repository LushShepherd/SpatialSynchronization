"""Calibration error metrics and trial row formatting."""

from __future__ import annotations

import json

import numpy as np

from lidar_ins_calib.observability import ObservabilityResult
from lidar_ins_calib.optimizer import CalibrationResult
from lidar_ins_calib.simulation import SimulationResult
from lidar_ins_calib.transforms import Extrinsic, rotation_component_error_deg, rotation_error_deg


def residual_rmse_mm(residuals_m: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(residuals_m))) * 1000.0)


def trial_metrics_row(
    experiment: str,
    variable: str,
    level: object,
    trial: int,
    seed: int,
    scene_name: str,
    trajectory_name: str,
    sim: SimulationResult,
    true_ext: Extrinsic,
    calibration: CalibrationResult,
    observability: ObservabilityResult,
    pair_id: str = "",
    base_trial_seed: int | None = None,
) -> dict:
    """Create one CSV row for a trial."""

    estimated = calibration.estimated_extrinsic
    initial = Extrinsic.from_vector(calibration.initial_x)
    rot_err = rotation_error_deg(estimated.rotation, true_ext.rotation)
    trans_error_vec_m = estimated.translation_m - true_ext.translation_m
    trans_err_mm = float(np.linalg.norm(trans_error_vec_m) * 1000.0)
    comp_rot_err = rotation_component_error_deg(estimated.rotation, true_ext.rotation)
    comp_trans_err_mm = trans_error_vec_m * 1000.0

    init_rot_err = rotation_error_deg(initial.rotation, true_ext.rotation)
    init_trans_err_mm = float(np.linalg.norm(initial.translation_m - true_ext.translation_m) * 1000.0)
    success = bool(calibration.optimizer_success and not observability.degenerate)
    message = calibration.message
    if observability.degenerate:
        message = f"{message}; observability={observability.message}"

    row = {
        "experiment": experiment,
        "variable": variable,
        "level": level,
        "trial": int(trial),
        "seed": int(seed),
        "pair_id": pair_id,
        "base_trial_seed": int(seed if base_trial_seed is None else base_trial_seed),
        "scene": scene_name,
        "trajectory": trajectory_name,
        "sampling_mode": sim.sampling_mode,
        "points_per_frame": int(sim.points_per_frame),
        "plane_count": int(sim.plane_count),
        "unique_plane_normal_count": int(sim.unique_plane_normal_count),
        "sphere_count": int(sim.sphere_count),
        "target_count": int(sim.target_count),
        "success": success,
        "optimizer_success": bool(calibration.optimizer_success),
        "degenerate": bool(observability.degenerate),
        "full_rank": bool(observability.rank >= 6),
        "rotation_error_deg": rot_err,
        "translation_error_mm": trans_err_mm,
        "roll_error_deg": float(comp_rot_err[0]),
        "pitch_error_deg": float(comp_rot_err[1]),
        "yaw_error_deg": float(comp_rot_err[2]),
        "tx_error_mm": float(comp_trans_err_mm[0]),
        "ty_error_mm": float(comp_trans_err_mm[1]),
        "tz_error_mm": float(comp_trans_err_mm[2]),
        "residual_rmse_mm": residual_rmse_mm(calibration.final_residuals_m),
        "initial_residual_rmse_mm": residual_rmse_mm(calibration.initial_residuals_m),
        "initial_rotation_error_deg": init_rot_err,
        "initial_translation_error_mm": init_trans_err_mm,
        "jacobian_rank": int(observability.rank),
        "condition_number": float(observability.condition_number),
        "condition_number_capped": bool(observability.condition_number_capped),
        "min_singular_value": float(observability.min_singular_value),
        "min_information_eigenvalue": float(observability.min_eigenvalue),
        "runtime_s": float(calibration.runtime_s),
        "nfev": int(calibration.nfev),
        "optimizer_status": int(calibration.status),
        "optimizer_cost": float(calibration.cost),
        "optimizer_optimality": float(calibration.optimality)
        if np.isfinite(calibration.optimality)
        else 1.0e30,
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
        "information_eigenvalues": json.dumps([float(v) for v in observability.information_eigenvalues]),
        "correlation_matrix": json.dumps(observability.correlation_matrix.round(8).tolist()),
        "point_count": int(len(sim.lidar_points_m)),
    }
    for key, value in sim.noise.__dict__.items():
        row[key] = float(value)
    return row


def summarize_trials(trials_df):
    """Create the required grouped summary table."""

    grouped = trials_df.groupby(["experiment", "variable", "level"], sort=False, dropna=False)
    rows = []

    def metric_stats(group, column: str, prefix: str, abs_value: bool = False) -> dict:
        values = group[column].astype(float)
        if abs_value:
            values = values.abs()
        return {
            f"{prefix}_mean": float(values.mean()),
            f"{prefix}_std": float(values.std(ddof=0)),
            f"{prefix}_median": float(values.median()),
            f"{prefix}_p95": float(values.quantile(0.95)),
        }

    for keys, group in grouped:
        experiment, variable, level = keys
        row = {
            "experiment": experiment,
            "variable": variable,
            "level": level,
            "count": int(len(group)),
            "sampling_mode": str(group["sampling_mode"].iloc[0]) if "sampling_mode" in group else "",
            "points_per_frame": int(group["points_per_frame"].iloc[0]) if "points_per_frame" in group else 0,
            "plane_count": int(group["plane_count"].iloc[0]) if "plane_count" in group else 0,
            "unique_plane_normal_count": int(group["unique_plane_normal_count"].iloc[0])
            if "unique_plane_normal_count" in group
            else 0,
            "sphere_count": int(group["sphere_count"].iloc[0]) if "sphere_count" in group else 0,
            "target_count": int(group["target_count"].iloc[0]) if "target_count" in group else 0,
            "optimizer_success_rate": float(group["optimizer_success"].mean()),
            "success_rate": float(group["success"].mean()),
            "degenerate_rate": float(group["degenerate"].mean()),
            "full_rank_rate": float(group["full_rank"].mean()),
            "jacobian_rank_median": float(group["jacobian_rank"].median()),
            "condition_number_median": float(group["condition_number"].median()),
            "condition_number_capped_rate": float(group["condition_number_capped"].mean()),
            "min_singular_value_median": float(group["min_singular_value"].median()),
            "min_information_eigenvalue_median": float(group["min_information_eigenvalue"].median()),
            "nfev_mean": float(group["nfev"].mean()),
            "runtime_mean_s": float(group["runtime_s"].mean()),
        }
        row.update(metric_stats(group, "rotation_error_deg", "rotation_error_deg"))
        row.update(metric_stats(group, "translation_error_mm", "translation_error_mm"))
        row.update(metric_stats(group, "residual_rmse_mm", "residual_rmse_mm"))
        row.update(metric_stats(group, "initial_residual_rmse_mm", "initial_residual_rmse_mm"))
        for column, prefix in [
            ("roll_error_deg", "roll_error_deg"),
            ("pitch_error_deg", "pitch_error_deg"),
            ("yaw_error_deg", "yaw_error_deg"),
            ("tx_error_mm", "tx_error_mm"),
            ("ty_error_mm", "ty_error_mm"),
            ("tz_error_mm", "tz_error_mm"),
        ]:
            row.update(metric_stats(group, column, prefix, abs_value=True))

        # Backward-compatible summary column names used by existing reports and plots.
        row["rotation_error_mean_deg"] = row["rotation_error_deg_mean"]
        row["rotation_error_std_deg"] = row["rotation_error_deg_std"]
        row["rotation_error_median_deg"] = row["rotation_error_deg_median"]
        row["rotation_error_p95_deg"] = row["rotation_error_deg_p95"]
        row["translation_error_mean_mm"] = row["translation_error_mm_mean"]
        row["translation_error_std_mm"] = row["translation_error_mm_std"]
        row["translation_error_median_mm"] = row["translation_error_mm_median"]
        row["translation_error_p95_mm"] = row["translation_error_mm_p95"]
        row["rmse_mean_mm"] = row["residual_rmse_mm_mean"]
        for axis in ["roll", "pitch", "yaw"]:
            row[f"{axis}_error_mean_deg"] = row[f"{axis}_error_deg_mean"]
            row[f"{axis}_error_std_deg"] = row[f"{axis}_error_deg_std"]
            row[f"{axis}_error_median_deg"] = row[f"{axis}_error_deg_median"]
            row[f"{axis}_error_p95_deg"] = row[f"{axis}_error_deg_p95"]
        for axis in ["tx", "ty", "tz"]:
            row[f"{axis}_error_mean_mm"] = row[f"{axis}_error_mm_mean"]
            row[f"{axis}_error_std_mm"] = row[f"{axis}_error_mm_std"]
            row[f"{axis}_error_median_mm"] = row[f"{axis}_error_mm_median"]
            row[f"{axis}_error_p95_mm"] = row[f"{axis}_error_mm_p95"]
        rows.append(row)
    import pandas as pd

    return pd.DataFrame(rows)
