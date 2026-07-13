"""Nonlinear least-squares LiDAR-to-INS extrinsic calibration."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from spatial_sync.residuals import calibration_residuals
from spatial_sync.simulation import Dataset
from spatial_sync.transforms import Extrinsic


@dataclass(frozen=True)
class CalibrationResult:
    initial_x: np.ndarray
    final_x: np.ndarray
    initial_residuals_m: np.ndarray
    final_residuals_m: np.ndarray
    jacobian: np.ndarray | None
    optimizer_success: bool
    status: int
    message: str
    cost: float
    optimality: float
    nfev: int
    runtime_s: float

    @property
    def estimated_extrinsic(self) -> Extrinsic:
        return Extrinsic.from_vector(self.final_x)


def calibrate_extrinsic(dataset: Dataset, initial: Extrinsic, config: dict) -> CalibrationResult:
    """Estimate the static LiDAR-to-INS extrinsic."""

    x0 = initial.as_vector()
    initial_residual = calibration_residuals(x0, dataset)
    opt = config["optimization"]
    start = perf_counter()
    # ``min_valid_points`` remains a legacy engineering recommendation.  It is
    # intentionally not an execution gate for the low-point observability study.
    execution_minimum = int(config["dataset"].get("absolute_execution_minimum", config["dataset"].get("min_valid_points", 6)))
    if dataset.retained_point_count < execution_minimum:
        return CalibrationResult(
            initial_x=x0,
            final_x=x0.copy(),
            initial_residuals_m=initial_residual,
            final_residuals_m=initial_residual.copy(),
            jacobian=None,
            optimizer_success=False,
            status=-10,
            message="below_execution_minimum",
            cost=float(np.sum(initial_residual**2) * 0.5),
            optimality=float("inf"),
            nfev=0,
            runtime_s=perf_counter() - start,
        )
    try:
        result = least_squares(
            calibration_residuals,
            x0,
            args=(dataset,),
            loss="linear",
            max_nfev=int(opt.get("max_nfev", 100)),
            xtol=float(opt.get("xtol", 1.0e-11)),
            ftol=float(opt.get("ftol", 1.0e-11)),
            gtol=float(opt.get("gtol", 1.0e-11)),
        )
        final_residual = calibration_residuals(result.x, dataset)
        success = bool(result.success and np.all(np.isfinite(result.x)) and np.all(np.isfinite(final_residual)))
        return CalibrationResult(
            initial_x=x0,
            final_x=np.asarray(result.x, dtype=float),
            initial_residuals_m=initial_residual,
            final_residuals_m=final_residual,
            jacobian=np.asarray(result.jac, dtype=float),
            optimizer_success=success,
            status=int(result.status),
            message=str(result.message),
            cost=float(result.cost),
            optimality=float(result.optimality),
            nfev=int(result.nfev),
            runtime_s=perf_counter() - start,
        )
    except Exception as exc:  # noqa: BLE001 - failed trials must be recorded.
        return CalibrationResult(
            initial_x=x0,
            final_x=x0.copy(),
            initial_residuals_m=initial_residual,
            final_residuals_m=initial_residual.copy(),
            jacobian=None,
            optimizer_success=False,
            status=-999,
            message=f"exception: {exc}",
            cost=float(np.sum(initial_residual**2) * 0.5),
            optimality=float("inf"),
            nfev=0,
            runtime_s=perf_counter() - start,
        )
