"""Experiment execution and output writing."""

from __future__ import annotations

import logging
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from spatial_sync.config import create_run_directory, deep_update, provenance, resolve_config, update_latest, write_json, write_yaml
from spatial_sync.metrics import rank_factors, summarize_trials, trial_metrics_row
from spatial_sync.observability import analyze_observability
from spatial_sync.optimizer import calibrate_extrinsic
from spatial_sync.plotting import generate_all_plots
from spatial_sync.reporting import generate_report
from spatial_sync.simulation import Dataset, simulate_dataset
from spatial_sync.transforms import Extrinsic, convention_summary


LOGGER = logging.getLogger(__name__)


def run_experiment_config(config: dict, run_dir: Path | None = None, update_latest_link: bool = True) -> Path:
    label = str(config.get("experiment", {}).get("name", "experiment"))
    target_dir = run_dir or create_run_directory(config, label)
    rows, first_dataset = _run_config_rows(config)
    _write_outputs(config, target_dir, rows, first_dataset)
    return update_latest(target_dir) if update_latest_link else target_dir


def run_suite_config(suite_path: str | Path, run_dir: Path | None = None, update_latest_link: bool = True) -> Path:
    suite = resolve_config(suite_path)
    label = str(suite.get("suite", {}).get("name", "suite"))
    run_dir = run_dir or create_run_directory(suite, label)
    all_rows: list[dict] = []
    first_dataset: Dataset | None = None
    base = Path(suite["_config_path"]).parent
    for entry in suite.get("suite", {}).get("experiments", []):
        exp_cfg = resolve_config((base / str(entry)).resolve())
        exp_cfg["run"] = deep_update(exp_cfg.get("run", {}), suite.get("run", {}))
        exp_cfg["dataset"] = deep_update(exp_cfg.get("dataset", {}), suite.get("dataset", {}))
        rows, dataset = _run_config_rows(exp_cfg)
        all_rows.extend(rows)
        if first_dataset is None:
            first_dataset = dataset
    if not all_rows:
        raise ValueError("Suite did not produce any trials.")
    _write_outputs(suite, run_dir, all_rows, first_dataset)
    return update_latest(run_dir) if update_latest_link else run_dir


def _run_config_rows(config: dict) -> tuple[list[dict], Dataset | None]:
    experiment = config.get("experiment", {})
    name = str(experiment.get("name", "single_run"))
    factor = str(experiment.get("factor", "none"))
    factors = list(experiment.get("factors", []))
    levels = list(experiment.get("levels", [0]))
    trials_per_level = int(config["run"].get("trials_per_level", 1))
    base_seed = int(config["seed"])
    rows: list[dict] = []
    first_dataset: Dataset | None = None
    total = max(1, len(levels) * trials_per_level)
    LOGGER.info("Running experiment %s with %d trials", name, total)
    counter = 0
    for level in levels:
        for trial in range(trials_per_level):
            counter += 1
            trial_seed = base_seed + 1009 * counter
            trial_config = deepcopy(config)
            if factors:
                for factor_path in factors:
                    _set_path(trial_config, str(factor_path), level)
            elif factor != "none":
                _set_path(trial_config, factor, level)
            dataset = simulate_dataset(trial_config, trial_seed, collect_records=(first_dataset is None))
            first_dataset = first_dataset or dataset
            calibration = calibrate_extrinsic(dataset, _initial_extrinsic(trial_config, dataset.true_extrinsic, trial_seed), trial_config)
            observability = analyze_observability(calibration.jacobian, trial_config)
            rows.append(trial_metrics_row(name, factor, level, trial, trial_seed, dataset, calibration, observability))
            if counter == 1 or counter == total or counter % 10 == 0:
                LOGGER.info("Completed %d/%d", counter, total)
    return rows, first_dataset


def _write_outputs(config: dict, run_dir: Path, rows: list[dict], dataset: Dataset | None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)
    write_yaml(run_dir / "resolved_config.yaml", config)
    prov = provenance(config)
    prov["conventions"] = convention_summary()
    write_json(run_dir / "provenance.json", prov)
    if dataset is not None:
        write_json(run_dir / "targets.json", dataset.scene.to_json())
        poses = config["poses"]["items"]
        write_json(run_dir / "poses.json", {"poses": poses})
        dataset.rays.to_csv(run_dir / "rays.csv", index=False, encoding="utf-8")
        dataset.hits.to_csv(run_dir / "hits.csv", index=False, encoding="utf-8")
    trials = pd.DataFrame(rows)
    numeric_cols = trials.select_dtypes(include=[np.number]).columns
    trials[numeric_cols] = trials[numeric_cols].replace([np.inf, -np.inf], 1.0e30).fillna(0.0)
    summaries = summarize_trials(trials)
    rankings = rank_factors(summaries)
    failures = trials.loc[~trials["success"]].copy()
    obs_cols = [
        "experiment",
        "level",
        "trial",
        "jacobian_rank",
        "scaled_condition_number",
        "scaled_min_singular_value",
        "min_information_eigenvalue",
        "degenerate",
        "message",
    ]
    trials.to_csv(run_dir / "trials.csv", index=False, encoding="utf-8")
    summaries.to_csv(run_dir / "summaries.csv", index=False, encoding="utf-8")
    failures.to_csv(run_dir / "failures.csv", index=False, encoding="utf-8")
    trials[obs_cols].to_csv(run_dir / "observability.csv", index=False, encoding="utf-8")
    rankings.to_csv(run_dir / "factor_rankings.csv", index=False, encoding="utf-8")
    generate_all_plots(run_dir)
    generate_report(run_dir)


def _initial_extrinsic(config: dict, truth: Extrinsic, seed: int) -> Extrinsic:
    opt = config["optimization"]
    rng = np.random.default_rng(seed + 7919)
    rot_error = np.asarray(opt.get("initial_rotation_error_deg", [0.0, 0.0, 0.0]), dtype=float)
    trans_error = np.asarray(opt.get("initial_translation_error_m", [0.0, 0.0, 0.0]), dtype=float)
    if float(opt.get("random_initial_rotation_std_deg", 0.0)) > 0.0:
        rot_error = rot_error + rng.normal(0.0, float(opt["random_initial_rotation_std_deg"]), size=3)
    if float(opt.get("random_initial_translation_std_m", 0.0)) > 0.0:
        trans_error = trans_error + rng.normal(0.0, float(opt["random_initial_translation_std_m"]), size=3)
    return Extrinsic(Rotation.from_euler("xyz", rot_error, degrees=True) * truth.rotation, truth.translation_m + trans_error)


def _set_path(config: dict, dotted: str, value: object) -> None:
    cursor = config
    parts = dotted.split(".")
    for key in parts[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[parts[-1]] = value
