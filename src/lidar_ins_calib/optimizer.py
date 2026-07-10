"""Nonlinear least-squares extrinsic calibration."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from lidar_ins_calib.residuals import calibration_residuals
from lidar_ins_calib.simulation import SimulationResult
from lidar_ins_calib.transforms import Extrinsic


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


def calibrate_extrinsic(
    sim: SimulationResult,
    initial: Extrinsic,
    config: dict,
) -> CalibrationResult:
    """Estimate LiDAR-to-INS extrinsic using SciPy least_squares."""

    opt = config["optimization"]
    x0 = initial.as_vector()
    initial_residual = calibration_residuals(x0, sim)
    start = perf_counter()
    try:
        result = least_squares(
            calibration_residuals,
            x0,
            args=(sim,),
            loss=str(opt.get("loss", "linear")),
            f_scale=float(opt.get("huber_f_scale_m", 0.02)),
            max_nfev=int(opt.get("max_nfev", 80)),
            xtol=float(opt.get("xtol", 1.0e-11)),
            ftol=float(opt.get("ftol", 1.0e-11)),
            gtol=float(opt.get("gtol", 1.0e-11)),
        )
        final_residual = calibration_residuals(result.x, sim)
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
    except Exception as exc:  # noqa: BLE001 - failures must be recorded, not hidden.
        runtime = perf_counter() - start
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
            runtime_s=runtime,
        )
