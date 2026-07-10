"""Observability analysis from the calibration Jacobian."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservabilityResult:
    rank: int
    singular_values: np.ndarray
    information_eigenvalues: np.ndarray
    min_eigenvalue: float
    condition_number: float
    min_singular_value: float
    condition_number_capped: bool
    correlation_matrix: np.ndarray
    degenerate: bool
    message: str


def analyze_observability(jacobian: np.ndarray | None, config: dict) -> ObservabilityResult:
    """Analyze local observability using the final least-squares Jacobian."""

    obs_cfg = config["observability"]
    cap = float(obs_cfg["finite_condition_cap"])
    if jacobian is None or jacobian.size == 0 or not np.all(np.isfinite(jacobian)):
        return ObservabilityResult(
            rank=0,
            singular_values=np.zeros(6),
            information_eigenvalues=np.zeros(6),
            min_eigenvalue=0.0,
            condition_number=cap,
            min_singular_value=0.0,
            condition_number_capped=True,
            correlation_matrix=np.eye(6),
            degenerate=True,
            message="invalid_jacobian",
        )

    singular = np.linalg.svd(jacobian, compute_uv=False)
    if len(singular) < 6:
        singular = np.pad(singular, (0, 6 - len(singular)), constant_values=0.0)

    rank = int(np.linalg.matrix_rank(jacobian, tol=float(obs_cfg["rank_tolerance"])))
    min_singular = float(np.min(singular))
    max_singular = float(np.max(singular))
    raw_condition = np.inf if min_singular <= 0.0 else max_singular / min_singular
    capped = bool(raw_condition >= cap)
    condition = cap if capped else raw_condition

    info = jacobian.T @ jacobian
    info = 0.5 * (info + info.T)
    eigvals = np.linalg.eigvalsh(info)
    eigvals = np.clip(eigvals, 0.0, None)
    min_eig = float(np.min(eigvals)) if len(eigvals) else 0.0

    cov = np.linalg.pinv(info, rcond=1.0e-12)
    diag = np.sqrt(np.maximum(np.diag(cov), 1.0e-30))
    corr = cov / np.outer(diag, diag)
    corr = np.clip(corr, -1.0, 1.0)

    reasons: list[str] = []
    if rank < 6:
        reasons.append(f"rank_deficient_{rank}")
    if condition >= float(obs_cfg["weak_condition_number"]):
        reasons.append("ill_conditioned")
    if min_singular <= float(obs_cfg["weak_min_singular_value"]):
        reasons.append("small_min_singular")

    return ObservabilityResult(
        rank=rank,
        singular_values=singular,
        information_eigenvalues=eigvals,
        min_eigenvalue=min_eig,
        condition_number=float(condition),
        min_singular_value=min_singular,
        condition_number_capped=capped,
        correlation_matrix=corr,
        degenerate=bool(reasons),
        message=";".join(reasons) if reasons else "observable",
    )
