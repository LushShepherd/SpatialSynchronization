"""Crash-resilient first-stage calibration-field geometry screening."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import traceback

import pandas as pd

from spatial_sync.config import create_run_directory, provenance, update_latest, write_json, write_yaml
from spatial_sync.experiments import _initial_extrinsic
from spatial_sync.metrics import summarize_trials, trial_metrics_row
from spatial_sync.observability import analyze_observability
from spatial_sync.optimizer import calibrate_extrinsic
from spatial_sync.simulation import simulate_dataset


# Deterministic maximin-like progressive order; the first three span x/y/z.
CENTERS = [[8, -1.8, .5], [7.2, 1.8, 2.4], [9, 0, 0], [7, -2.2, 2.7], [9, 2.2, 2.7], [8, 0, 3.4], [6.8, 0, 1.3], [9.2, -2, 1.4], [7.5, 2.3, .2], [8.7, -1.4, 3], [6.9, 1.3, 3.1], [9.3, 1, .5]]
NORMALS = [[-1, 0, 0], [0, -1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, 1]]
KEYS = ["experiment", "level", "comparison_mode", "trial"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _targets(kind: str, count: int, size: float) -> dict:
    planes, spheres = [], []
    for index, (center, normal) in enumerate(zip(CENTERS[:count], NORMALS[:count], strict=True)):
        if kind == "sphere_only" or (kind == "mixed_equal" and index >= count // 2):
            spheres.append({"id": f"t{index + 1}", "center_m": center, "radius_m": size / 2.0})
        else:
            planes.append({"id": f"t{index + 1}", "center_m": center, "normal": normal, "width_m": size, "height_m": size})
    return {"scene_name": kind, "planes": planes, "spheres": spheres, "feature_size_m": size, "sphere_size_interpretation": "diameter"}


def conditions(spec: dict, selected: str | None = None, modes: list[str] | None = None) -> list[tuple[str, str, int, float, str]]:
    active_modes = modes or spec["comparison_modes"]
    result: list[tuple[str, str, int, float, str]] = []
    if selected in (None, "type"):
        result += [("target_type", value, 6, 1.0, mode) for mode in active_modes for value in spec["target_types"]]
    if selected in (None, "count"):
        result += [("target_count", f"{value}_plane", value, 1.0, mode) for mode in active_modes for value in spec["counts"]]
        result += [("target_count", f"{value}_sphere", value, 1.0, mode) for mode in active_modes for value in spec["counts"]]
    if selected in (None, "size"):
        result += [("target_size", f"{value:g}_plane", 6, value, mode) for mode in active_modes for value in spec["sizes_m"]]
        result += [("target_size", f"{value:g}_sphere", 6, value, mode) for mode in active_modes for value in spec["sizes_m"]]
    return result


def _read_rows(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    try:
        frame = pd.read_csv(path, on_bad_lines="skip")
    except (pd.errors.EmptyDataError, UnicodeDecodeError):
        return []
    if not set(KEYS).issubset(frame.columns):
        return []
    frame = frame.dropna(subset=KEYS).drop_duplicates(KEYS, keep="last")
    return frame.to_dict("records")


def _atomic_csv(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8")
    temp.replace(path)


def _log(root: Path, text: str) -> None:
    line = f"{_now()} {text}"
    print(line, flush=True)
    with (root / "run.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _progress(root: Path, rows: list[dict], total: int, status: str, current: tuple[str, str, str, int] | None, started: str) -> None:
    successes = sum(bool(row.get("success", False)) for row in rows)
    payload = {"planned_trials": total, "completed_trials": len(rows), "successful_trials": successes, "failed_trials": len(rows) - successes, "status": status, "started_at": started, "updated_at": _now()}
    if current:
        payload.update(dict(zip(("current_experiment", "current_level", "current_mode", "current_trial"), current, strict=True)))
    write_json(root / "progress.json", payload)
    (root / "heartbeat.txt").write_text(f"{payload['updated_at']} {status} {len(rows)}/{total}\n", encoding="utf-8")


def _failure_row(experiment: str, label: str, mode: str, trial: int, seed: int, count: int, size: float, kind: str, exc: Exception) -> dict:
    return {"experiment": experiment, "factor": "condition", "level": label, "trial": trial, "seed": seed, "comparison_mode": mode, "target_type": kind, "target_count": count, "plane_size_m": size if kind != "sphere_only" else 0.0, "sphere_diameter_m": size if kind != "plane_only" else 0.0, "sphere_radius_m": size / 2.0 if kind != "plane_only" else 0.0, "success": False, "optimizer_success": False, "degenerate": True, "message": f"exception: {type(exc).__name__}: {exc}", "exception_type": type(exc).__name__, "exception_message": str(exc), "exception_traceback": traceback.format_exc(limit=6)}


def finalize_phase1(root: Path, config: dict | None = None, *, update_latest_link: bool = False) -> Path:
    rows = _read_rows(root / "raw_trials.csv")
    if not rows:
        raise ValueError("No valid raw_trials.csv rows available for finalize.")
    _atomic_csv(root / "raw_trials.csv", rows)
    trials = pd.DataFrame(rows)
    trials.to_csv(root / "trials.csv", index=False, encoding="utf-8")
    summaries = summarize_trials(trials)
    summaries.to_csv(root / "summary_statistics.csv", index=False, encoding="utf-8")
    summaries.to_csv(root / "summaries.csv", index=False, encoding="utf-8")
    failures = trials.loc[~trials["success"].fillna(False).astype(bool)]
    failures.to_csv(root / "failure_records.csv", index=False, encoding="utf-8")
    failures.to_csv(root / "failures.csv", index=False, encoding="utf-8")
    from spatial_sync.phase1_outputs import generate_phase1_outputs
    generate_phase1_outputs(root)
    return update_latest(root) if update_latest_link and config is not None else root


def run_phase1(config: dict, *, selected: str | None = None, trials: int | None = None, modes: list[str] | None = None, run_dir: Path | None = None, resume: bool = False, finalize: bool = True, stop_after: int | None = None) -> Path:
    spec = config["experiment"]["phase1_geometry"]
    repetitions = int(trials or spec["trials_per_condition"])
    plan = conditions(spec, selected, modes)
    total = len(plan) * repetitions
    root = run_dir or create_run_directory(config, "geometry_screening_phase1")
    root.mkdir(parents=True, exist_ok=True)
    raw_path = root / "raw_trials.csv"
    rows = _read_rows(raw_path) if resume else []
    if not resume and raw_path.exists():
        raise FileExistsError(f"Output already exists; use --resume: {raw_path}")
    done = {tuple(str(row[key]) for key in KEYS) for row in rows}
    started = _now()
    write_yaml(root / "experiment_config.yaml", config)
    write_json(root / "provenance.json", provenance(config))
    (root / "environment_info.txt").write_text(json.dumps(provenance(config), ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{"progressive_index": index + 1, "center_m": center, "normal": normal} for index, (center, normal) in enumerate(zip(CENTERS, NORMALS, strict=True))]).to_csv(root / "target_layout.csv", index=False, encoding="utf-8")
    _progress(root, rows, total, "running", None, started)
    completed_here = 0
    try:
        for experiment, label, count, size, mode in plan:
            kind = "plane_only" if label.endswith("_plane") else "sphere_only" if label.endswith("_sphere") else label
            for trial in range(repetitions):
                key = (experiment, label, mode, trial)
                if tuple(str(value) for value in key) in done:
                    continue
                seed = int(config["seed"]) + 1009 * trial
                _progress(root, rows, total, "running", key, started)
                try:
                    trial_config = deepcopy(config)
                    trial_config["targets"] = _targets(kind, count, size)
                    trial_config["dataset"]["retained_points"] = int(spec["equal_valid_points"]) if mode == "equal_valid_points" else int(config["dataset"]["retained_points"])
                    dataset = simulate_dataset(trial_config, seed, collect_records=False)
                    calibration = calibrate_extrinsic(dataset, _initial_extrinsic(trial_config, dataset.true_extrinsic, seed), trial_config)
                    row = trial_metrics_row(experiment, "condition", label, trial, seed, dataset, calibration, analyze_observability(calibration.jacobian, trial_config))
                    row.update({"comparison_mode": mode, "target_type": kind, "target_count": count, "plane_size_m": size if kind != "sphere_only" else 0.0, "sphere_diameter_m": size if kind != "plane_only" else 0.0, "sphere_radius_m": size / 2.0 if kind != "plane_only" else 0.0, "fair_point_budget": int(spec["equal_valid_points"]) if mode == "equal_valid_points" else 0, "fair_budget_satisfied": mode != "equal_valid_points" or dataset.natural_hit_count >= int(spec["equal_valid_points"]), "exception_type": "", "exception_message": "", "exception_traceback": ""})
                    if not row["fair_budget_satisfied"]:
                        row["success"] = False
                        row["message"] = str(row["message"]) + "; insufficient_points_for_fair_budget"
                except Exception as exc:  # A failed trial is data, not a fatal suite error.
                    row = _failure_row(experiment, label, mode, trial, seed, count, size, kind, exc)
                rows.append(row)
                done.add(tuple(str(value) for value in key))
                _atomic_csv(raw_path, rows)
                completed_here += 1
                _progress(root, rows, total, "running", key, started)
                if completed_here % 5 == 0 or completed_here == 1:
                    _log(root, f"completed {len(rows)}/{total}, success={sum(bool(x.get('success', False)) for x in rows)}, failure={sum(not bool(x.get('success', False)) for x in rows)}")
                gc.collect()
                if stop_after is not None and completed_here >= stop_after:
                    raise KeyboardInterrupt("test interruption")
    except KeyboardInterrupt:
        _atomic_csv(raw_path, rows)
        _progress(root, rows, total, "interrupted", None, started)
        _log(root, "interrupted after checkpoint flush")
        raise
    except BaseException:
        _atomic_csv(raw_path, rows)
        (root / "fatal_error.log").write_text(traceback.format_exc(), encoding="utf-8")
        _progress(root, rows, total, "failed", None, started)
        raise
    _progress(root, rows, total, "completed", None, started)
    _log(root, f"completed {len(rows)}/{total}, success={sum(bool(x.get('success', False)) for x in rows)}, failure={sum(not bool(x.get('success', False)) for x in rows)}")
    return finalize_phase1(root, config, update_latest_link=finalize) if finalize else root
