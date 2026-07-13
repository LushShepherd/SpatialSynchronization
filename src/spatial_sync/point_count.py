"""Per-target point-density sensitivity experiment.

Unlike the preserved legacy ``point_count_sensitivity_low_range`` experiment,
the independent variable here is *valid points per target*, never a global
point budget.  A full noisy physical scan is made once per condition/trial and
all point-count conditions consume deterministic target-local prefixes.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

from spatial_sync.experiments import _initial_extrinsic
from spatial_sync.observability import analyze_observability
from spatial_sync.optimizer import CalibrationResult, calibrate_extrinsic
from spatial_sync.phase1 import CENTERS, NORMALS
from spatial_sync.residuals import calibration_residuals
from spatial_sync.simulation import Dataset, simulate_dataset
from spatial_sync.transforms import rotation_component_error_deg, rotation_error_deg

KEYS = ["layout_id", "target_type", "points_per_target", "trial_id"]


def targets_for_layout(kind: str, layout_id: str, spec: dict) -> dict:
    """Return the historical 4/8-target geometry, without changing its physics."""
    count = int(spec[layout_id]["target_count"])
    selected = [0, 1, 2, 3] if layout_id == "minimal_layout" else [0, 1, 2, 3, 5, 6, 7, 8]
    size = float(spec[layout_id]["target_size_m"])
    planes, spheres = [], []
    for number, source in enumerate(selected[:count], 1):
        if kind == "plane":
            planes.append({"id": f"t{number}", "center_m": CENTERS[source], "normal": NORMALS[source], "width_m": size, "height_m": size})
        else:
            spheres.append({"id": f"t{number}", "center_m": CENTERS[source], "radius_m": size / 2.0})
    return {"scene_name": f"points_per_target_{kind}_{layout_id}", "planes": planes, "spheres": spheres, "feature_size_m": size, "sphere_size_interpretation": "diameter"}


def _seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def nested_stratified_indices(data: Dataset, points_per_target: int, *, base_seed: int, trial: int, target_type: str, layout_id: str, active_ids: list[str]) -> tuple[np.ndarray, dict]:
    """Select exactly ``m`` points from every target, or report insufficiency.

    Each target has one deterministic permutation; therefore the m-prefix is a
    strict prefix of the (m+1)-prefix.  No target may donate points to another.
    """
    requested = int(points_per_target)
    available = {tid: np.flatnonzero(data.target_id == tid) for tid in active_ids}
    insufficient = {tid: int(len(ids)) for tid, ids in available.items() if len(ids) < requested}
    audit = {"target_count": len(active_ids), "points_per_target": requested,
             "total_points_expected": requested * len(active_ids),
             "available_per_target": {tid: int(len(ids)) for tid, ids in available.items()},
             "insufficient_targets": insufficient,
             "sampling_valid": not insufficient}
    if insufficient:
        audit.update({"per_target_point_counts": {tid: 0 for tid in active_ids}, "total_points_actual": 0})
        return np.empty(0, dtype=int), audit
    chosen = []
    for tid in active_ids:
        order = available[tid][np.random.default_rng(_seed(base_seed, trial, target_type, layout_id, tid)).permutation(len(available[tid]))]
        chosen.extend(order[:requested])
    indices = np.asarray(sorted(chosen), dtype=int)
    audit.update({"per_target_point_counts": {tid: requested for tid in active_ids}, "total_points_actual": int(len(indices))})
    return indices, audit


def subset_dataset(data: Dataset, indices: np.ndarray) -> Dataset:
    fields = ("lidar_points_m", "scan_indices", "pose_indices", "target_type", "target_id", "target_index", "plane_normals_w", "plane_points_w", "sphere_centers_w", "sphere_radii_m")
    return replace(data, **{field: getattr(data, field)[indices] for field in fields}, retained_point_count=int(len(indices)))


def _raw_jacobian(data: Dataset, x0: np.ndarray) -> np.ndarray | None:
    try:
        from scipy.optimize._numdiff import approx_derivative
        return np.asarray(approx_derivative(lambda x: calibration_residuals(x, data), x0, method="3-point"), dtype=float)
    except Exception:
        return None


def _skipped(x0: np.ndarray, data: Dataset, jacobian: np.ndarray | None, reason: str) -> CalibrationResult:
    residual = calibration_residuals(x0, data)
    return CalibrationResult(x0, x0.copy(), residual, residual.copy(), jacobian, False, -11, reason, float(np.sum(residual ** 2) / 2), float("inf"), 0, 0.0)


def _read(path: Path) -> list[dict]:
    return pd.read_csv(path).drop_duplicates(KEYS, keep="last").to_dict("records") if path.exists() and path.stat().st_size else []


def _write(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False, encoding="utf-8"); tmp.replace(path)


def _targets_for_expansion(root: Path) -> set[tuple[str, str, int]]:
    saved = root / "summaries" / "expanded_conditions.csv"
    if saved.exists():
        frame = pd.read_csv(saved); return set(zip(frame.layout_id, frame.target_type, frame.points_per_target.astype(int)))
    raw = pd.read_csv(root / "raw" / "trials.csv"); raw = raw.loc[raw.trial_id < 30]
    chosen = set()
    for (layout, kind), group in raw.groupby(["layout_id", "target_type"]):
        rates = group.groupby("points_per_target").accuracy_success.mean().sort_index()
        points = {4, 60}
        for threshold in (.05, .5, .95):
            hit = rates.index[rates >= threshold]
            if len(hit): points.update([int(hit[0]), max(4, int(hit[0]) - 1)])
        # Include the steepest success-rate transition and its predecessor.
        delta = rates.diff().abs()
        if delta.notna().any(): points.update([int(delta.idxmax()), max(4, int(delta.idxmax()) - 1)])
        chosen.update((layout, kind, point) for point in points)
    out = pd.DataFrame(sorted(chosen), columns=["layout_id", "target_type", "points_per_target"]); out["target_trials"] = 100
    saved.parent.mkdir(parents=True, exist_ok=True); out.to_csv(saved, index=False, encoding="utf-8")
    return chosen


def run_points_per_target(config: dict, *, run_dir: Path, trials: int | None = None, resume: bool = False, expansion_only: bool = False) -> Path:
    spec = config["experiment"]["points_per_target_sensitivity"]
    root = run_dir
    for child in ("configs", "raw", "summaries", "figures/zh", "figures/en", "reports/zh", "reports/en", "logs", "replay"):
        (root / child).mkdir(parents=True, exist_ok=True)
    raw_path = root / "raw" / "trials.csv"; rows = _read(raw_path) if resume else []
    if raw_path.exists() and not resume: raise FileExistsError(f"Use --resume for {raw_path}")
    levels = [int(v) for v in spec["points_per_target_values"]]
    selected = _targets_for_expansion(root) if expansion_only else None
    repetitions = int(trials or (spec["expanded_trials"] if expansion_only else spec["screening_trials"]))
    if expansion_only and not resume: raise ValueError("Expansion requires --resume.")
    (root / "configs" / "resolved_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    done = {(str(r.layout_id), str(r.target_type), int(r.points_per_target), int(r.trial_id)) for r in pd.DataFrame(rows).itertuples(index=False)} if rows else set()
    by_target = _read(root / "raw" / "per_target_points.csv") if resume else []
    total = 4 * len(levels) * repetitions
    def checkpoint(status: str) -> None:
        (root / "logs" / "progress.json").write_text(json.dumps({"status": status, "rows": len(rows), "updated_at": datetime.now(timezone.utc).isoformat(), "planned": total}, indent=2), encoding="utf-8")
    checkpoint("running")
    try:
        for layout_id in ("minimal_layout", "full_layout"):
            target_count = int(spec[layout_id]["target_count"]); active_ids = [f"t{i}" for i in range(1, target_count + 1)]
            for kind in ("plane", "sphere"):
                for trial_id in range(repetitions):
                    needed = [m for m in levels if (not expansion_only or (layout_id, kind, m) in selected) and (layout_id, kind, m, trial_id) not in done]
                    if not needed: continue
                    seed = int(config["seed"]) + 1009 * trial_id
                    trial_config = deepcopy(config); trial_config["targets"] = targets_for_layout(kind, layout_id, spec); trial_config["dataset"]["retained_points"] = 0
                    # One physical scan/noise realization is reused by all m.
                    full = simulate_dataset(trial_config, seed)
                    initial = _initial_extrinsic(trial_config, full.true_extrinsic, seed); initial_x = initial.as_vector()
                    for m in needed:
                        indices, audit = nested_stratified_indices(full, m, base_seed=int(config["seed"]), trial=trial_id, target_type=kind, layout_id=layout_id, active_ids=active_ids)
                        data = subset_dataset(full, indices)
                        raw_jac = _raw_jacobian(data, initial_x) if audit["sampling_valid"] else None
                        obs = analyze_observability(raw_jac, trial_config)
                        reason = "" if audit["sampling_valid"] else "insufficient_points_per_target"
                        if reason: cal = _skipped(initial_x, data, raw_jac, reason)
                        elif obs.rank < 6: cal = _skipped(initial_x, data, raw_jac, "rank_deficient")
                        elif obs.degenerate: cal = _skipped(initial_x, data, raw_jac, "ill_conditioned")
                        else: cal = calibrate_extrinsic(data, initial, trial_config)
                        finite = bool(np.all(np.isfinite(cal.final_x)))
                        converged = bool(cal.optimizer_success and finite)
                        accuracy = bool(converged and not obs.degenerate and obs.rank >= 6)
                        if not reason and not accuracy: reason = "optimizer_failed" if not converged else ("rank_deficient" if obs.rank < 6 else "ill_conditioned")
                        rot = rotation_component_error_deg(cal.estimated_extrinsic.rotation, data.true_extrinsic.rotation) if finite else [np.nan] * 3
                        trans = cal.estimated_extrinsic.translation_m - data.true_extrinsic.translation_m if finite else np.full(3, np.nan)
                        sv = obs.scaled_singular_values
                        row = {"experiment_id": "points_per_target_sensitivity", "trial_id": trial_id, "seed": seed, "target_type": kind, "layout_id": layout_id, "target_count": target_count, "points_per_target": m, "total_points_expected": audit["total_points_expected"], "total_points_actual": audit["total_points_actual"], "per_target_point_counts": json.dumps(audit["per_target_point_counts"], sort_keys=True), "scan_count": len(full.ins_positions_wi_m), "valid_full_scan_points": full.natural_hit_count, "residual_count": data.retained_point_count, "jacobian_rows": obs.jacobian_rows, "jacobian_cols": obs.jacobian_columns, "jacobian_rank": obs.rank, "minimum_singular_value": obs.scaled_min_singular_value, "maximum_singular_value": float(np.max(sv)), "condition_number": obs.scaled_condition_number, "rotation_scale_rad": 1.0, "translation_scale_m": "column_norm", "initial_cost": float(np.sum(cal.initial_residuals_m ** 2) / 2), "final_cost": cal.cost, "iteration_count": cal.nfev, "optimizer_converged": converged, "accuracy_success": accuracy, "failure_reason": reason, "rotation_error_deg": rotation_error_deg(cal.estimated_extrinsic.rotation, data.true_extrinsic.rotation) if finite else np.nan, "roll_error_deg": rot[0], "pitch_error_deg": rot[1], "yaw_error_deg": rot[2], "translation_error_m": float(np.linalg.norm(trans)) if finite else np.nan, "translation_error_mm": float(np.linalg.norm(trans) * 1000) if finite else np.nan, "translation_x_error_m": trans[0], "translation_y_error_m": trans[1], "translation_z_error_m": trans[2], "runtime_s": cal.runtime_s, "sampling_valid": audit["sampling_valid"], "insufficient_targets": json.dumps(audit["insufficient_targets"], sort_keys=True)}
                        row.update({f"singular_value_{i + 1}": float(sv[i]) for i in range(6)})
                        rows.append(row); done.add((layout_id, kind, m, trial_id))
                        by_target.extend({"layout_id": layout_id, "target_type": kind, "trial_id": trial_id, "points_per_target": m, "target_id": tid, "used_points": count} for tid, count in audit["per_target_point_counts"].items())
                        _write(raw_path, rows); _write(root / "raw" / "per_target_points.csv", by_target)
                        if len(rows) % 20 == 0: checkpoint("running")
        checkpoint("completed")
    except BaseException:
        _write(raw_path, rows); (root / "logs" / "fatal_error.log").write_text(traceback.format_exc(), encoding="utf-8"); checkpoint("failed"); raise
    return finalize_points_per_target(root)


def _stats(values: pd.Series, name: str) -> dict:
    values = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty: return {f"{name}_{s}": np.nan for s in ("mean", "median", "std", "iqr", "p05", "p25", "p75", "p95", "rmse", "min", "max")}
    return {f"{name}_mean": values.mean(), f"{name}_median": values.median(), f"{name}_std": values.std(), f"{name}_iqr": values.quantile(.75)-values.quantile(.25), f"{name}_p05": values.quantile(.05), f"{name}_p25": values.quantile(.25), f"{name}_p75": values.quantile(.75), f"{name}_p95": values.quantile(.95), f"{name}_rmse": float(np.sqrt(np.mean(values ** 2))), f"{name}_min": values.min(), f"{name}_max": values.max()}


def finalize_points_per_target(root: Path) -> Path:
    raw = pd.read_csv(root / "raw" / "trials.csv"); keys = ["target_type", "layout_id", "target_count", "points_per_target"]
    records = []
    for values, group in raw.groupby(keys, sort=True):
        row = dict(zip(keys, values)); row.update({"trial_count": len(group), "valid_trial_count": int(group.sampling_valid.sum()), "converged_count": int(group.optimizer_converged.sum()), "convergence_rate": group.optimizer_converged.mean(), "success_count": int(group.accuracy_success.sum()), "success_rate": group.accuracy_success.mean()})
        for metric in ("rotation_error_deg", "translation_error_m", "translation_error_mm", "roll_error_deg", "pitch_error_deg", "yaw_error_deg", "translation_x_error_m", "translation_y_error_m", "translation_z_error_m", "minimum_singular_value", "condition_number", "runtime_s"): row.update(_stats(group.loc[group.accuracy_success, metric] if "error" in metric else group[metric], metric))
        records.append(row)
    summary = pd.DataFrame(records); summary.to_csv(root / "summaries" / "descriptive_statistics.csv", index=False, encoding="utf-8")
    raw.groupby([*keys, "failure_reason"], dropna=False).size().reset_index(name="count").to_csv(root / "summaries" / "failure_summary.csv", index=False, encoding="utf-8")
    checks = integrity_checks(raw, root / "raw" / "per_target_points.csv")
    (root / "summaries" / "integrity_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    _plots_and_reports(root, raw, summary, checks)
    return root


def integrity_checks(raw: pd.DataFrame, per_target_path: Path) -> dict:
    per = pd.read_csv(per_target_path)
    equal = per.used_points.eq(per.points_per_target).all()
    totals = raw.total_points_actual.eq(raw.total_points_expected).where(raw.sampling_valid, raw.total_points_actual.eq(0)).all()
    unique = not raw.duplicated(KEYS).any()
    required = ["points_per_target", "target_count", "total_points_actual", "residual_count", "jacobian_rank", "failure_reason"]
    # Empty failure_reason is the explicit, valid encoding of a successful run;
    # pandas reads empty CSV cells as NaN unless it is normalized here.
    missing = {field: int(raw[field].isna().sum()) for field in required if field != "failure_reason"}
    missing["failure_reason"] = 0
    return {"primary_key_unique": bool(unique), "required_missing_counts": missing, "equal_per_target_counts": bool(equal), "total_points_consistent": bool(totals), "rows": int(len(raw)), "all_passed": bool(unique and equal and totals and not any(missing.values()))}


def _plots_and_reports(root: Path, raw: pd.DataFrame, summary: pd.DataFrame, checks: dict) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for path in (Path("C:/Windows/Fonts/simhei.ttf"), Path("C:/Windows/Fonts/times.ttf")):
        if path.exists(): font_manager.fontManager.addfont(str(path))
    # The remote publication workstation supplies both fonts.  Keep the font
    # selection explicit so Chinese text is never silently substituted there.
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False
    labels = {"en": ("Valid Points per Target", "Points-per-target sensitivity", "Times New Roman"), "zh": ("每靶标有效点数", "每靶标点数敏感性", "SimHei")}
    plots = [("rotation_error_deg_median", "Rotation error (deg)", "总旋转误差 (deg)", "tab:blue"), ("translation_error_mm_median", "Translation error (mm)", "总平移误差 (mm)", "tab:orange"), ("convergence_rate", "Convergence rate", "收敛率", "tab:blue"), ("success_rate", "Success rate", "成功率", "tab:blue"), ("minimum_singular_value_median", "Minimum singular value", "最小奇异值", "tab:blue"), ("condition_number_median", "Condition number", "条件数", "tab:blue"), ("runtime_s_median", "Runtime (s)", "运行时间 (s)", "tab:blue")]
    for lang, (xlabel, title, font) in labels.items():
        folder = root / "figures" / lang
        plt.rcParams["font.family"] = font
        for metric, en, zh, color in plots:
            fig, ax = plt.subplots(figsize=(7, 7))
            for (layout, kind), g in summary.groupby(["layout_id", "target_type"]): ax.plot(g.points_per_target, g[metric], color=color, marker="o", label=f"{layout} / {kind}")
            ax.set(xlabel=xlabel, ylabel=en if lang == "en" else zh, title=title); ax.legend(fontsize=8); fig.tight_layout()
            fig.savefig(folder / f"{metric}.png", dpi=300, bbox_inches="tight"); fig.savefig(folder / f"{metric}.pdf", bbox_inches="tight"); plt.close(fig)
        # Component plots and equal-total control are derived from the same raw table.
        for filename, metrics, ylabel in (("rotation_components", ["roll_error_deg", "pitch_error_deg", "yaw_error_deg"], "deg"), ("translation_components", ["translation_x_error_m", "translation_y_error_m", "translation_z_error_m"], "m")):
            fig, ax = plt.subplots(figsize=(7, 7))
            for metric in metrics:
                g = raw.loc[raw.accuracy_success].groupby("points_per_target")[metric].median(); ax.plot(g.index, g.values, marker="o", label=metric)
            ax.set(xlabel=xlabel, ylabel=ylabel, title=title); ax.legend(); fig.tight_layout(); fig.savefig(folder / f"{filename}.png", dpi=300, bbox_inches="tight"); fig.savefig(folder / f"{filename}.pdf", bbox_inches="tight"); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 7));
        for count, g in summary.groupby("target_count"): ax.scatter(g.target_count * g.points_per_target, g.rotation_error_deg_median, label=f"{count} targets")
        ax.set(xlabel="Total points" if lang == "en" else "总点数", ylabel="Rotation error (deg)" if lang == "en" else "总旋转误差 (deg)", title=title); ax.legend(); fig.tight_layout(); fig.savefig(folder / "equal_total_points_control.png", dpi=300, bbox_inches="tight"); fig.savefig(folder / "equal_total_points_control.pdf", bbox_inches="tight"); plt.close(fig)
    for lang in labels:
        text = (f"# 每靶标有效点数敏感性实验\n\n本实验横坐标是**每个靶标参与优化的有效点数**，而不是整个场景的总点数。对 {len(raw)} 条记录，完整性检查：`{json.dumps(checks, ensure_ascii=False)}`。每个 trial 先执行完整 LiDAR 光线追踪、角度/距离噪声和有限目标交点，再按 target_id 使用确定性嵌套前缀。旧 4–60 实验是总点数预算，不能与本结果直接混用。\n\n结果、图表与 1/sqrt(m) 拟合应以 `summaries/descriptive_statistics.csv` 为准；扩展条件由初筛成功率跃迁自动选取。\n" if lang == "zh" else f"# Points-per-target sensitivity experiment\n\nThe horizontal axis is **valid points per target**, not total scene points. There are {len(raw)} records; integrity check: `{json.dumps(checks)}`. Every trial first performs full LiDAR ray tracing, angular/range noise and finite-target intersections, then applies deterministic target_id-stratified nested prefixes. The legacy 4–60 experiment used a total-point budget and is not directly comparable.\n\nUse `summaries/descriptive_statistics.csv` for results, figures and 1/sqrt(m) fitting; key expansions are selected from screening success-rate transitions.\n")
        (root / "reports" / lang / f"experiment_report_{lang}.md").write_text(text, encoding="utf-8")


# Backward-compatible import names for external scripts; the legacy config is
# intentionally rejected so ambiguous global budgets cannot be run by accident.
def run_point_count(config: dict, **kwargs):
    if "points_per_target_sensitivity" not in config.get("experiment", {}):
        raise ValueError("Deprecated global point_count configuration: use points_per_target_sensitivity.yaml.")
    return run_points_per_target(config, **kwargs)
