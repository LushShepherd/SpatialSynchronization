"""Scaled local observability metrics from the calibration Jacobian."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservabilityResult:
    rank: int
    rank_threshold: float
    jacobian_rows: int
    jacobian_columns: int
    singular_values: np.ndarray
    scaled_singular_values: np.ndarray
    information_eigenvalues: np.ndarray
    min_information_eigenvalue: float
    condition_number: float
    scaled_condition_number: float
    min_singular_value: float
    scaled_min_singular_value: float
    degenerate: bool
    message: str


def analyze_observability(jacobian: np.ndarray | None, config: dict) -> ObservabilityResult:
    obs_cfg = config["observability"]
    if jacobian is None or jacobian.size == 0 or not np.all(np.isfinite(jacobian)):
        return _invalid("invalid_jacobian")
    singular = np.linalg.svd(jacobian, compute_uv=False)
    singular = _six(singular)
    col_norm = np.linalg.norm(jacobian, axis=0)
    col_norm[col_norm <= 1.0e-12] = 1.0
    scaled_jac = jacobian / col_norm
    scaled = _six(np.linalg.svd(scaled_jac, compute_uv=False))
    # Data observability is defined on the *raw residual Jacobian*, never on a
    # scaled/regularized Hessian.  Scaled values are retained only as diagnostics.
    rank_threshold = float(obs_cfg.get("rank_tolerance", 1.0e-8))
    rank = int(np.linalg.matrix_rank(jacobian, tol=rank_threshold))
    min_sv = float(np.min(singular))
    scaled_min = float(np.min(scaled))
    condition = _condition(singular, float(obs_cfg.get("finite_condition_cap", 1.0e30)))
    scaled_condition = _condition(scaled, float(obs_cfg.get("finite_condition_cap", 1.0e30)))
    info = scaled_jac.T @ scaled_jac
    info = 0.5 * (info + info.T)
    eig = np.clip(np.linalg.eigvalsh(info), 0.0, None)
    reasons: list[str] = []
    required_rank = int(config["dataset"].get("required_jacobian_rank", 6))
    if rank < required_rank:
        reasons.append(f"rank_deficient_{rank}")
    if scaled_condition >= float(obs_cfg.get("weak_condition_number", 1.0e8)):
        reasons.append("ill_conditioned")
    if scaled_min <= float(obs_cfg.get("weak_min_singular_value", 1.0e-6)):
        reasons.append("small_min_singular")
    return ObservabilityResult(
        rank=rank,
        rank_threshold=rank_threshold,
        jacobian_rows=int(jacobian.shape[0]),
        jacobian_columns=int(jacobian.shape[1]),
        singular_values=singular,
        scaled_singular_values=scaled,
        information_eigenvalues=eig,
        min_information_eigenvalue=float(np.min(eig)) if len(eig) else 0.0,
        condition_number=condition,
        scaled_condition_number=scaled_condition,
        min_singular_value=min_sv,
        scaled_min_singular_value=scaled_min,
        degenerate=bool(reasons),
        message=";".join(reasons) if reasons else "observable",
    )


def _invalid(message: str) -> ObservabilityResult:
    zeros = np.zeros(6)
    return ObservabilityResult(
        rank=0,
        rank_threshold=0.0,
        jacobian_rows=0,
        jacobian_columns=0,
        singular_values=zeros,
        scaled_singular_values=zeros,
        information_eigenvalues=zeros,
        min_information_eigenvalue=0.0,
        condition_number=1.0e30,
        scaled_condition_number=1.0e30,
        min_singular_value=0.0,
        scaled_min_singular_value=0.0,
        degenerate=True,
        message=message,
    )


def _six(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) < 6:
        arr = np.pad(arr, (0, 6 - len(arr)), constant_values=0.0)
    return arr[:6]


def _condition(singular: np.ndarray, cap: float) -> float:
    minimum = float(np.min(singular))
    maximum = float(np.max(singular))
    if minimum <= 0.0:
        return cap
    return float(min(maximum / minimum, cap))
