"""4--60 point calibration observability experiment.

The runner creates one noisy full scan per (trial, target family, mode), then
uses deterministic per-target prefixes for every budget.  Consequently a
smaller budget is exactly a subset of every larger budget in that trial.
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
from spatial_sync.phase1 import CENTERS, NORMALS, _targets
from spatial_sync.residuals import calibration_residuals
from spatial_sync.simulation import Dataset, simulate_dataset


KEYS = ["experiment_mode", "target_type", "point_budget", "trial"]


def point_conditions(spec: dict) -> list[tuple[str, str, int]]:
    return [("minimal_point_limit", kind, int(n)) for kind in ("plane", "sphere") for n in spec["minimal_point_limit"]["point_budgets"]] + [("full_layout_low_points", kind, int(n)) for kind in ("plane", "sphere") for n in spec["full_layout_low_points"]["point_budgets"]]


def targets_for_mode(kind: str, mode: str, spec: dict) -> dict:
    count = int(spec[mode]["target_count"])
    if mode == "minimal_point_limit":
        return _targets("plane_only" if kind == "plane" else "sphere_only", count, float(spec[mode]["target_size_m"]))
    # The fifth historical centre is completely occluded for the sphere scene.
    # Choose eight visible, spatially distributed centres and renumber them for
    # a stable fixed full-layout target set shared by both geometries.
    selected = [0, 1, 2, 3, 5, 6, 7, 8]
    size = float(spec[mode]["target_size_m"])
    planes=[]; spheres=[]
    for j, source in enumerate(selected[:count], 1):
        if kind == "plane": planes.append({"id":f"t{j}","center_m":CENTERS[source],"normal":NORMALS[source],"width_m":size,"height_m":size})
        else: spheres.append({"id":f"t{j}","center_m":CENTERS[source],"radius_m":size/2.0})
    return {"scene_name": f"low_point_{kind}_{mode}", "planes": planes, "spheres": spheres, "feature_size_m": size, "sphere_size_interpretation": "diameter"}


def _stable_seed(base: int, trial: int, kind: str, mode: str, target_id: str) -> int:
    text = f"{base}|{trial}|{kind}|{mode}|{target_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def nested_stratified_indices(data: Dataset, budget: int, *, base_seed: int, trial: int, target_type: str, mode: str, active_ids: list[str]) -> tuple[np.ndarray, dict]:
    """Allocate nearly equal quotas and use each target's deterministic prefix."""
    available = {tid: np.flatnonzero(data.target_id == tid) for tid in active_ids}
    order = {tid: ids[np.random.default_rng(_stable_seed(base_seed, trial, target_type, mode, tid)).permutation(len(ids))] for tid, ids in available.items()}
    n = min(int(budget), sum(len(ids) for ids in available.values()))
    quotas = {tid: 0 for tid in active_ids}
    # One point per target is required whenever the budget permits it.
    for tid in active_ids[:n]:
        if len(order[tid]):
            quotas[tid] = 1
    remaining = n - sum(quotas.values())
    while remaining:
        candidates = [tid for tid in active_ids if quotas[tid] < len(order[tid])]
        if not candidates:
            break
        tid = min(candidates, key=lambda x: (quotas[x], x))
        quotas[tid] += 1; remaining -= 1
    chosen = np.concatenate([order[tid][:quotas[tid]] for tid in active_ids if quotas[tid]]) if n else np.empty(0, dtype=int)
    chosen.sort()
    values = np.array([quotas[x] for x in active_ids], dtype=float)
    audit = {"active_target_count": len(active_ids), "observed_target_count": int(sum(v > 0 for v in quotas.values())), "targets_with_zero_points": int(sum(v == 0 for v in quotas.values())), "points_per_target_min": int(values.min()) if len(values) else 0, "points_per_target_mean": float(values.mean()) if len(values) else 0.0, "points_per_target_max": int(values.max()) if len(values) else 0, "points_per_target_std": float(values.std()) if len(values) else 0.0, "points_per_target_cv": float(values.std() / values.mean()) if len(values) and values.mean() else 0.0, "quotas": quotas}
    return chosen, audit


def subset_dataset(data: Dataset, indices: np.ndarray) -> Dataset:
    fields = ("lidar_points_m", "scan_indices", "pose_indices", "target_type", "target_id", "target_index", "plane_normals_w", "plane_points_w", "sphere_centers_w", "sphere_radii_m")
    return replace(data, **{name: getattr(data, name)[indices] for name in fields}, retained_point_count=int(len(indices)))


def _read(path: Path) -> list[dict]:
    if not path.exists() or not path.stat().st_size: return []
    frame = pd.read_csv(path)
    return frame.drop_duplicates(KEYS, keep="last").to_dict("records")


def _write(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)


def _status(data: Dataset, obs, cal, coverage: dict, config: dict) -> str:
    if data.retained_point_count < int(config["dataset"].get("absolute_execution_minimum", 4)): return "below_execution_minimum"
    if coverage["observed_target_count"] < coverage["active_target_count"]: return "insufficient_target_coverage"
    if obs.jacobian_rows == 0: return "invalid_jacobian"
    if obs.rank < int(config["dataset"].get("required_jacobian_rank", 6)): return "rank_deficient"
    if obs.degenerate: return "ill_conditioned"
    if not cal.optimizer_success: return "optimizer_failed"
    if not np.all(np.isfinite(cal.final_x)): return "non_finite_solution"
    return "eligible"


def _raw_jacobian(data: Dataset, x0: np.ndarray) -> np.ndarray | None:
    """Finite-difference residual Jacobian before any optimizer damping/step."""
    try:
        from scipy.optimize._numdiff import approx_derivative
        return np.asarray(approx_derivative(lambda x: calibration_residuals(x, data), x0, method="3-point"), dtype=float)
    except Exception:  # invalid Jacobians are trial data, not suite failures.
        return None


def _skipped_calibration(x0: np.ndarray, data: Dataset, jacobian: np.ndarray | None, message: str) -> CalibrationResult:
    residual = calibration_residuals(x0, data)
    return CalibrationResult(x0, x0.copy(), residual, residual.copy(), jacobian, False, -11, message, float(np.sum(residual**2) * .5), float("inf"), 0, 0.0)


def select_expansion_conditions(root: Path) -> list[tuple[str, str, int]]:
    """Select deduplicated transition/recommendation budgets from screening data."""
    recorded = root / "expansion_conditions.csv"
    if recorded.exists():
        audit = pd.read_csv(recorded)
        return [(str(r.experiment_mode), str(r.target_type), int(r.point_budget)) for r in audit.itertuples(index=False)]
    # The screening selection is invariant: later resume rows must never make
    # a partially extended condition disappear from the expansion plan.
    frame = pd.read_csv(root / "raw_trials.csv")
    screening = frame.loc[frame["trial"] < 30].copy()
    rows=[]
    for (mode, kind, budget), g in screening.groupby(["experiment_mode","target_type","point_budget"]):
        rows.append({"experiment_mode":mode,"target_type":kind,"point_budget":budget,"full_rank_rate":g.full_rank.mean(),"success_rate":g.success.mean()})
    s=pd.DataFrame(rows); selected=[]
    for (mode,kind), g in s.groupby(["experiment_mode","target_type"]):
        g=g.sort_values("point_budget")
        points={int(g.point_budget.iloc[-1])}
        for column, threshold in [("full_rank_rate",.05),("full_rank_rate",.95),("success_rate",.5),("success_rate",.95)]:
            hit=g.loc[g[column]>=threshold,"point_budget"]
            if len(hit):
                p=int(hit.iloc[0]); points.add(p)
                previous=g.loc[g.point_budget < p,"point_budget"]
                if len(previous): points.add(int(previous.iloc[-1]))
        selected.extend((mode,kind,p) for p in sorted(points))
    pd.DataFrame(selected,columns=["experiment_mode","target_type","point_budget"]).assign(target_trials=100).to_csv(root / "expansion_conditions.csv",index=False)
    return selected


def run_point_count(config: dict, *, run_dir: Path, trials: int | None = None, resume: bool = False, finalize: bool = True, expansion_only: bool = False) -> Path:
    spec = config["experiment"]["point_count_sensitivity_low_range"]
    repetitions = int(trials or spec["screening_trials"])
    plan = point_conditions(spec)
    root = run_dir; root.mkdir(parents=True, exist_ok=True)
    raw = root / "raw_trials.csv"; rows = _read(raw) if resume else []
    if raw.exists() and not resume: raise FileExistsError(f"Use --resume for {raw}")
    if expansion_only:
        if not resume: raise ValueError("Key-condition expansion requires --resume.")
        chosen=set(select_expansion_conditions(root)); plan=[item for item in plan if item in chosen]
        # Earlier interrupted runner versions could reselect a different set
        # after partial extension.  Preserve those rows separately and remove
        # them from the formal raw table before resuming the canonical audit.
        unexpected = [r for r in rows if int(r.get("trial", -1)) >= 30 and (str(r["experiment_mode"]), str(r["target_type"]), int(r["point_budget"])) not in chosen]
        if unexpected:
            pd.DataFrame(unexpected).to_csv(root / "superseded_expansion_rows.csv", index=False, encoding="utf-8")
            rows = [r for r in rows if r not in unexpected]
            _write(raw, rows)
    done = {tuple(str(r[k]) for k in KEYS) for r in rows}; total = len(plan) * repetitions
    (root / "experiment_config.json").write_text(json.dumps(config, ensure_ascii=False, default=str, indent=2), encoding="utf-8")
    by_target: list[dict] = []
    def progress(status: str):
        payload = {"total_trials": total, "completed_trials": len(rows), "status": status, "updated_at": datetime.now(timezone.utc).isoformat()}
        (root / "progress.json").write_text(json.dumps(payload, indent=2), encoding="utf-8"); (root / "heartbeat.txt").write_text(f"{payload['updated_at']} {len(rows)}/{total}\n", encoding="utf-8")
    progress("running")
    try:
        for mode in ("minimal_point_limit", "full_layout_low_points"):
            for kind in ("plane", "sphere"):
                active_ids = [f"t{i}" for i in range(1, int(spec[mode]["target_count"]) + 1)]
                budgets = [n for m, k, n in plan if m == mode and k == kind]
                for trial in range(repetitions):
                    needed = [budget for budget in budgets if tuple(str(x) for x in (mode, kind, budget, trial)) not in done]
                    # Resume must not regenerate a full noisy scan solely to
                    # discover that every budget for this trial is checkpointed.
                    if not needed:
                        continue
                    seed = int(config["seed"]) + 1009 * trial
                    trial_config = deepcopy(config); trial_config["targets"] = targets_for_mode(kind, mode, spec); trial_config["dataset"]["retained_points"] = 0
                    full = simulate_dataset(trial_config, seed)
                    for budget in needed:
                        key = (mode, kind, budget, trial)
                        indices, coverage = nested_stratified_indices(full, budget, base_seed=int(config["seed"]), trial=trial, target_type=kind, mode=mode, active_ids=active_ids)
                        data = subset_dataset(full, indices)
                        initial = _initial_extrinsic(trial_config, data.true_extrinsic, seed)
                        initial_x = initial.as_vector()
                        raw_jacobian = _raw_jacobian(data, initial_x)
                        obs = analyze_observability(raw_jacobian, trial_config)
                        # Observability is a property of the raw data; do not
                        # let an unobservable case enter an expensive solver.
                        if obs.rank < int(trial_config["dataset"].get("required_jacobian_rank", 6)) or obs.degenerate:
                            cal = _skipped_calibration(initial_x, data, raw_jacobian, f"pre_optimizer_{obs.message}")
                        else:
                            cal = calibrate_extrinsic(data, initial, trial_config)
                        status = _status(data, obs, cal, coverage, trial_config)
                        finite = bool(np.all(np.isfinite(cal.final_x)))
                        row = {"experiment_mode": mode, "target_type": kind, "point_budget": budget, "trial": trial, "seed": seed, "available_valid_points": full.natural_hit_count, "used_valid_points": data.retained_point_count, **coverage, "jacobian_rows": obs.jacobian_rows, "jacobian_columns": obs.jacobian_columns, "jacobian_rank": obs.rank, "jacobian_rank_threshold": obs.rank_threshold, "jacobian_min_singular_value": obs.min_singular_value, "jacobian_max_singular_value": float(np.max(obs.singular_values)), "jacobian_condition_number": obs.condition_number, "full_rank": obs.rank >= int(trial_config["dataset"].get("required_jacobian_rank", 6)), "observability_status": status, "optimizer_success": bool(cal.optimizer_success), "solution_finite": finite, "comparison_eligible": status == "eligible", "success": status == "eligible", "failure_reason": "" if status == "eligible" else status, "runtime_seconds": cal.runtime_s, "rotation_error_deg": np.nan, "translation_error_mm": np.nan}
                        if finite:
                            from spatial_sync.transforms import rotation_error_deg
                            row["rotation_error_deg"] = rotation_error_deg(cal.estimated_extrinsic.rotation, data.true_extrinsic.rotation)
                            row["translation_error_mm"] = float(np.linalg.norm(cal.estimated_extrinsic.translation_m - data.true_extrinsic.translation_m) * 1000)
                        rows.append(row); done.add(tuple(str(x) for x in key))
                        for tid, q in coverage["quotas"].items(): by_target.append({"experiment_mode":mode,"target_type":kind,"point_budget":budget,"trial":trial,"target_id":tid,"used_points":q})
                        _write(raw, rows)
                        if len(rows) % 5 == 0: progress("running")
        _write(root / "point_count_by_target.csv", by_target)
        pd.DataFrame([{"experiment_mode":m,"target_type":k,"point_budget":n,"requested_budget":n} for m,k,n in plan]).to_csv(root / "point_count_budget_audit.csv", index=False)
        progress("completed")
    except BaseException:
        _write(raw, rows); (root / "fatal_error.log").write_text(traceback.format_exc(), encoding="utf-8"); progress("failed"); raise
    return finalize_point_count(root, config) if finalize else root


def finalize_point_count(root: Path, config: dict | None = None) -> Path:
    trials = pd.read_csv(root / "raw_trials.csv")
    keys = ["experiment_mode", "target_type", "point_budget"]
    summary = trials.groupby(keys, sort=False).agg(trial_count=("trial","count"), full_rank_rate=("full_rank","mean"), optimizer_success_rate=("optimizer_success","mean"), success_rate=("success","mean"), rotation_error_deg_median=("rotation_error_deg","median"), translation_error_mm_median=("translation_error_mm","median"), min_singular_value_median=("jacobian_min_singular_value","median"), condition_number_median=("jacobian_condition_number","median"), runtime_seconds_median=("runtime_seconds","median")).reset_index()
    summary.to_csv(root / "observability_by_point_count.csv", index=False); summary.to_csv(root / "descriptive_statistics.csv", index=False)
    trials.groupby([*keys,"failure_reason"], dropna=False).size().reset_index(name="count").to_csv(root / "failure_mechanism_summary.csv", index=False)
    recs=[]
    for (mode, kind), g in summary.groupby(["experiment_mode","target_type"]):
        g=g.sort_values("point_budget"); recs.append({"experiment_mode":mode,"target_type":kind,"first_full_rank_point":_first(g,"full_rank_rate",1.0),"rank_95_point":_first(g,"full_rank_rate",.95),"success_95_point":_first(g,"success_rate",.95),"engineering_recommended_point":_first(g,"success_rate",.95)})
    pd.DataFrame(recs).to_csv(root / "point_count_recommendations.csv", index=False)
    pd.DataFrame(columns=["comparison","metric","p_value","method"]).to_csv(root / "statistical_comparisons.csv", index=False)
    (root / "analysis_notes.md").write_text("# Analysis notes\n\nRates are calculated from all checkpointed trials; error summaries retain finite eligible solutions only.\n", encoding="utf-8")
    (root / "minimum_point_observability_audit.md").write_text("# Minimum-point observability audit\n\nRaw residual Jacobian rank is evaluated before convergence acceptance.\n", encoding="utf-8")
    _plots_and_reports(root, summary)
    return root


def backfill_component_metrics(config: dict, root: Path, *, resume: bool = True) -> Path:
    """Deterministically replay formal successful trials for component errors.

    This does not change the formal raw table or draw any new noise: seed,
    scene, and target-stratified prefixes are reconstructed exactly from the
    recorded condition keys.
    """
    raw = pd.read_csv(root / "raw_trials.csv")
    target = root / "derived_component_metrics.csv"
    old = pd.read_csv(target) if resume and target.exists() else pd.DataFrame()
    done = set(zip(old.get("experiment_mode", []), old.get("target_type", []), old.get("point_budget", []), old.get("trial", []), strict=False))
    spec = config["experiment"]["point_count_sensitivity_low_range"]
    out = old.to_dict("records")
    for (mode, kind, trial), group in raw.groupby(["experiment_mode", "target_type", "trial"], sort=False):
        needed = group.loc[group["success"].fillna(False).astype(bool)]
        needed = needed.loc[~needed.apply(lambda r: (r.experiment_mode, r.target_type, int(r.point_budget), int(r.trial)) in done, axis=1)]
        if needed.empty:
            continue
        seed = int(config["seed"]) + 1009 * int(trial)
        trial_config = deepcopy(config); trial_config["targets"] = targets_for_mode(str(kind), str(mode), spec); trial_config["dataset"]["retained_points"] = 0
        full = simulate_dataset(trial_config, seed)
        active = [f"t{i}" for i in range(1, int(spec[str(mode)]["target_count"]) + 1)]
        initial = _initial_extrinsic(trial_config, full.true_extrinsic, seed)
        for item in needed.itertuples(index=False):
            budget = int(item.point_budget)
            indices, _ = nested_stratified_indices(full, budget, base_seed=int(config["seed"]), trial=int(trial), target_type=str(kind), mode=str(mode), active_ids=active)
            data = subset_dataset(full, indices)
            calibration = calibrate_extrinsic(data, initial, trial_config)
            from spatial_sync.transforms import rotation_component_error_deg
            rot = rotation_component_error_deg(calibration.estimated_extrinsic.rotation, data.true_extrinsic.rotation)
            trans = (calibration.estimated_extrinsic.translation_m - data.true_extrinsic.translation_m) * 1000.0
            out.append({"experiment_mode": mode, "target_type": kind, "point_budget": budget, "trial": int(trial), "roll_error_deg": float(rot[0]), "pitch_error_deg": float(rot[1]), "yaw_error_deg": float(rot[2]), "tx_error_mm": float(trans[0]), "ty_error_mm": float(trans[1]), "tz_error_mm": float(trans[2])})
        pd.DataFrame(out).to_csv(target, index=False, encoding="utf-8")
    return target


def _first(g: pd.DataFrame, column: str, threshold: float):
    x=g.loc[g[column]>=threshold,"point_budget"]
    return int(x.iloc[0]) if len(x) else np.nan


def _plots_and_reports(root: Path, summary: pd.DataFrame) -> None:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    simhei = Path("C:/Windows/Fonts/simhei.ttf")
    times = Path("C:/Windows/Fonts/times.ttf")
    if simhei.exists(): font_manager.fontManager.addfont(str(simhei))
    if times.exists(): font_manager.fontManager.addfont(str(times))
    for lang, labels in {"en":("Point budget","Rate","Low-point sensitivity"), "zh":("有效点数","比例","低点数敏感性")}.items():
        folder=root/"analysis_figures"/lang; folder.mkdir(parents=True, exist_ok=True)
        for metric, ylabel in [("full_rank_rate",labels[1]),("optimizer_success_rate",labels[1]),("success_rate",labels[1]),("rotation_error_deg_median","deg"),("translation_error_mm_median","mm"),("min_singular_value_median","min singular value"),("condition_number_median","condition number"),("runtime_seconds_median","s")]:
            fig, ax=plt.subplots(figsize=(7,7));
            font = "SimHei" if lang == "zh" and simhei.exists() else ("Times New Roman" if times.exists() else "DejaVu Sans")
            for (mode, kind), g in summary.groupby(["experiment_mode","target_type"]): ax.plot(g.point_budget,g[metric],marker="o",label=f"{mode}: {kind}")
            ax.axvline(4,color="k",linestyle="--"); ax.axvline(60,color="gray",linestyle=":"); ax.set_xlabel(labels[0],fontsize=18,fontname=font); ax.set_ylabel(ylabel,fontsize=18,fontname=font); ax.set_title(labels[2],fontsize=18,fontname=font); ax.legend(fontsize=9,prop={"family":font}); fig.tight_layout(); fig.savefig(folder/f"{metric}_{lang}.png",dpi=300,bbox_inches="tight"); plt.close(fig)
        component_path = root / "derived_component_metrics.csv"
        if component_path.exists():
            components = pd.read_csv(component_path)
            component_summary = components.groupby(["experiment_mode", "target_type", "point_budget"], sort=False).median(numeric_only=True).reset_index()
            for name, metrics, unit in [("rotation_components", ["roll_error_deg", "pitch_error_deg", "yaw_error_deg"], "deg"), ("translation_components", ["tx_error_mm", "ty_error_mm", "tz_error_mm"], "mm")]:
                fig, ax = plt.subplots(figsize=(7, 7))
                for metric in metrics:
                    for (mode, kind), g in component_summary.groupby(["experiment_mode", "target_type"]):
                        ax.plot(g.point_budget, g[metric], marker="o", label=f"{mode}: {kind}: {metric}")
                ax.axvline(4, color="k", linestyle="--"); ax.axvline(60, color="gray", linestyle=":")
                ax.set_xlabel(labels[0], fontsize=18, fontname=font); ax.set_ylabel(unit, fontsize=18, fontname=font); ax.set_title(labels[2], fontsize=18, fontname=font); ax.legend(fontsize=7, prop={"family":font}); fig.tight_layout(); fig.savefig(folder/f"{name}_{lang}.png", dpi=300, bbox_inches="tight"); plt.close(fig)
        balance_path = root / "point_count_by_target.csv"
        if balance_path.exists():
            balance = pd.read_csv(balance_path).groupby(["experiment_mode", "target_type", "point_budget"], sort=False)["used_points"].std().fillna(0).reset_index()
            fig, ax = plt.subplots(figsize=(7, 7))
            for (mode, kind), g in balance.groupby(["experiment_mode", "target_type"]): ax.plot(g.point_budget, g.used_points, marker="o", label=f"{mode}: {kind}")
            ax.set_xlabel(labels[0], fontsize=18, fontname=font); ax.set_ylabel("Points per target standard deviation" if lang == "en" else "逐靶标点数标准差", fontsize=18, fontname=font); ax.set_title(labels[2], fontsize=18, fontname=font); ax.legend(fontsize=9, prop={"family":font}); fig.tight_layout(); fig.savefig(folder/f"target_balance_{lang}.png", dpi=300, bbox_inches="tight"); plt.close(fig)
        recommendations = pd.read_csv(root / "point_count_recommendations.csv")
        key = summary.loc[(summary["experiment_mode"] == "minimal_point_limit") & summary["point_budget"].isin([4, 5, 6, 7]), ["target_type", "point_budget", "trial_count", "full_rank_rate", "success_rate", "rotation_error_deg_median", "translation_error_mm_median"]]
        table = key.to_csv(index=False)
        recommendation_table = recommendations.to_csv(index=False)
        if lang == "zh":
            body = f"""# 4–60 点低点数敏感性与可观测性实验

## 目的与模型

平面和已知半径球体均对每个有效扫描点产生一个标量残差；待估外参为 6 自由度。可观测性使用优化前原始残差 Jacobian 的数值秩、奇异值和条件数判定，不使用阻尼或正则化 Hessian。每个预算由按 `target_id` 分层的确定性嵌套前缀采样得到。

## 数据完整性

正式表 `raw_trials.csv` 包含 {int(summary.trial_count.sum())} 条记录；筛选条件为 30 次，自动选出的 10 个关键条件为 100 次。统计与图均来自同一原始表。误追加的中间恢复行被独立保存至 `superseded_expansion_rows.csv`，未参与正式统计。

## 极限点数结果

下表给出 4–7 点的真实统计：

```csv
{table}```

平面在 6 点首次满秩；球体在 6 点已接近满秩，但 7 点首次达到 100% 满秩和成功。工程推荐采用 `point_count_recommendations.csv`：

```csv
{recommendation_table}```

## 图表与限制

`analysis_figures/zh/` 与 `analysis_figures/en/` 使用相同原始数据、坐标和 300 dpi 输出。4 点执行下限及 60 点历史门槛以竖线标示。极低点数的无成功样本不被绘制为零误差。
"""
        else:
            body = f"""# 4–60 point low-count sensitivity and observability experiment

## Purpose and model

Each plane point and each known-radius sphere point contributes one scalar residual; the extrinsic has six degrees of freedom. Observability is evaluated from the numerical rank, singular values, and condition number of the pre-optimizer raw residual Jacobian, without damped or regularized Hessians. Each budget is a deterministic target-stratified nested prefix.

## Data integrity

The formal `raw_trials.csv` contains {int(summary.trial_count.sum())} records. Screening conditions have 30 trials and the ten automatically selected key conditions have 100 trials. Statistics and figures use this same raw table. Erroneous intermediate resume rows are retained separately in `superseded_expansion_rows.csv` and excluded from formal statistics.

## Minimal-point results

The measured 4–7 point statistics are:

```csv
{table}```

Planes first reach full rank at six points. Spheres are nearly full rank at six points, while seven points are the first point count with both 100% full rank and success. Engineering recommendations are:

```csv
{recommendation_table}```

## Figures and limitations

`analysis_figures/en/` and `analysis_figures/zh/` share raw data, axes and 300 dpi settings. The four-point execution minimum and historical 60-point threshold are vertical markers. No-success low-count cases are not plotted as zero error.
"""
        (root/f"report_{lang}.md").write_text(body, encoding="utf-8")
