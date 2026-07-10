"""Monte Carlo experiment orchestration."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from lidar_ins_calib.config import package_versions, write_json, write_yaml
from lidar_ins_calib.metrics import summarize_trials, trial_metrics_row
from lidar_ins_calib.observability import analyze_observability
from lidar_ins_calib.optimizer import calibrate_extrinsic
from lidar_ins_calib.sensors import NoiseConfig
from lidar_ins_calib.simulation import run_simulation
from lidar_ins_calib.scene import GEOMETRY_FAMILY_SCENES, PLANE_GEOMETRY_SCENES, SPHERE_GEOMETRY_SCENES
from lidar_ins_calib.transforms import Extrinsic, true_extrinsic_from_config


LOGGER = logging.getLogger(__name__)


EXPERIMENT_ORDER = [
    "ideal",
    "lidar_range_noise",
    "ins_attitude_noise",
    "ins_position_noise",
    "motion_excitation",
    "scene_geometry",
    "plane_geometry",
    "sphere_geometry",
    "geometry_family",
    "time_offset",
]

GEOMETRY_EXPERIMENTS = {
    "plane_geometry": PLANE_GEOMETRY_SCENES,
    "sphere_geometry": SPHERE_GEOMETRY_SCENES,
    "geometry_family": GEOMETRY_FAMILY_SCENES,
}


@dataclass(frozen=True)
class TrialSpec:
    experiment: str
    variable: str
    level: object
    trial: int
    seed: int
    scene_name: str
    trajectory_name: str
    noise: NoiseConfig
    pair_id: str = ""
    base_trial_seed: int | None = None
    sampling_mode: str = "per_target"


def _base_noise(config: dict) -> dict:
    return {key: float(value) for key, value in config["noise_defaults"].items()}


def _comparison_noise(config: dict) -> dict:
    noise = _base_noise(config)
    for key, value in config["comparison_noise"].items():
        noise[key] = float(value)
    return noise


def _trial_seed(base_seed: int, trial_counter: int) -> int:
    return int(base_seed + 1009 * trial_counter)


def _paired_trial_seed(base_seed: int, experiment: str, trial: int) -> int:
    experiment_index = list(GEOMETRY_EXPERIMENTS).index(experiment) + 1
    return int(base_seed + 1_000_003 * experiment_index + 1009 * trial)


def _stream_seeds(seed: int) -> dict[str, int]:
    labels = ("scene_sampling", "lidar_noise", "ins_noise", "initial_extrinsic")
    spawned = np.random.SeedSequence(int(seed)).spawn(len(labels))
    return {
        label: int(sequence.generate_state(1, dtype=np.uint32)[0])
        for label, sequence in zip(labels, spawned, strict=True)
    }


def build_trial_specs(config: dict, experiment_names: Iterable[str] | None = None) -> list[TrialSpec]:
    """Build all trial specifications for the requested experiments."""

    names = list(experiment_names or EXPERIMENT_ORDER)
    repeats = int(config["run"]["repeats"])
    base_seed = int(config["seed"])
    specs: list[TrialSpec] = []
    counter = 0

    for experiment in names:
        if experiment not in config["experiments"]:
            raise ValueError(f"Unknown experiment: {experiment}")
        exp_cfg = config["experiments"][experiment]
        variable = str(exp_cfg["variable"])
        if experiment in GEOMETRY_EXPERIMENTS:
            levels = list(exp_cfg["levels"])
            sampling_mode = str(config.get("geometry_sampling", {}).get("mode", "equal_total"))
            for trial in range(repeats):
                base_trial_seed = _paired_trial_seed(base_seed, experiment, trial)
                pair_id = f"{experiment}_{trial:04d}"
                for level in levels:
                    specs.append(
                        TrialSpec(
                            experiment=experiment,
                            variable=variable,
                            level=level,
                            trial=trial,
                            seed=base_trial_seed,
                            scene_name=str(level),
                            trajectory_name="strong_6dof",
                            noise=NoiseConfig.from_mapping(_comparison_noise(config)),
                            pair_id=pair_id,
                            base_trial_seed=base_trial_seed,
                            sampling_mode=sampling_mode,
                        )
                    )
            continue

        for level in exp_cfg["levels"]:
            for trial in range(repeats):
                noise_map = _base_noise(config)
                scene_name = "multi_plane_spheres"
                trajectory_name = "strong_6dof"
                sampling_mode = "per_target"

                if experiment == "lidar_range_noise":
                    noise_map["lidar_range_std_mm"] = float(level)
                elif experiment == "ins_attitude_noise":
                    noise_map["ins_attitude_std_deg"] = float(level)
                elif experiment == "ins_position_noise":
                    noise_map["ins_position_std_mm"] = float(level)
                elif experiment == "motion_excitation":
                    noise_map = _comparison_noise(config)
                    trajectory_name = str(level)
                elif experiment == "scene_geometry":
                    noise_map = _comparison_noise(config)
                    scene_name = str(level)
                elif experiment == "time_offset":
                    noise_map["time_offset_ms"] = float(level)
                elif experiment == "ideal":
                    pass
                else:
                    raise ValueError(f"Unhandled experiment: {experiment}")

                counter += 1
                specs.append(
                    TrialSpec(
                        experiment=experiment,
                        variable=variable,
                        level=level,
                        trial=trial,
                        seed=_trial_seed(base_seed, counter),
                        scene_name=scene_name,
                        trajectory_name=trajectory_name,
                        noise=NoiseConfig.from_mapping(noise_map),
                        pair_id=f"{experiment}_{level}_{trial}",
                        base_trial_seed=None,
                        sampling_mode=sampling_mode,
                    )
                )
    return specs


def _initial_extrinsic(config: dict, true_ext: Extrinsic, seed: int) -> Extrinsic:
    opt = config["optimization"]
    rng = np.random.default_rng(seed + 7919)
    base_error = Rotation.from_euler("xyz", opt["initial_rotation_error_deg"], degrees=True)
    rand_rot = Rotation.from_rotvec(
        rng.normal(0.0, np.deg2rad(float(opt["random_initial_rotation_std_deg"])), size=3)
    )
    initial_rot = rand_rot * base_error * true_ext.rotation
    initial_t = (
        true_ext.translation_m
        + np.asarray(opt["initial_translation_error_m"], dtype=float)
        + rng.normal(0.0, float(opt["random_initial_translation_std_m"]), size=3)
    )
    return Extrinsic(initial_rot, initial_t)


def run_trial(config: dict, spec: TrialSpec) -> dict:
    """Run one simulation and calibration trial."""

    true_ext = true_extrinsic_from_config(config)
    stream_seed_source = spec.base_trial_seed if spec.base_trial_seed is not None else spec.seed
    streams = _stream_seeds(stream_seed_source)
    sim = run_simulation(
        config,
        spec.scene_name,
        spec.trajectory_name,
        spec.noise,
        spec.seed,
        sampling_mode=spec.sampling_mode,
        stream_seeds=streams,
    )
    initial = _initial_extrinsic(config, true_ext, streams["initial_extrinsic"])
    calibration = calibrate_extrinsic(sim, initial, config)
    observability = analyze_observability(calibration.jacobian, config)
    return trial_metrics_row(
        spec.experiment,
        spec.variable,
        spec.level,
        spec.trial,
        spec.seed,
        spec.scene_name,
        spec.trajectory_name,
        sim,
        true_ext,
        calibration,
        observability,
        pair_id=spec.pair_id,
        base_trial_seed=spec.base_trial_seed,
    )


def run_experiments(
    config: dict,
    run_dir: Path,
    experiment_names: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the requested experiments and write CSV plus metadata."""

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "data").mkdir(exist_ok=True)
    (run_dir / "figures").mkdir(exist_ok=True)
    write_yaml(run_dir / "config.yaml", config)

    true_ext = true_extrinsic_from_config(config)
    metadata = {
        "profile": config.get("profile", "unknown"),
        "seed": int(config["seed"]),
        "started_at_unix": time.time(),
        "true_extrinsic": {
            "translation_m": [float(v) for v in true_ext.translation_m],
            "rotvec": [float(v) for v in true_ext.rotation.as_rotvec()],
            "euler_xyz_deg": [float(v) for v in true_ext.rotation.as_euler("xyz", degrees=True)],
            "rotation_convention": "column-vector active rotation; p_W=R_WI@(R_IL@p_L+t_IL)+t_WI",
        },
        "versions": package_versions(),
    }
    write_json(run_dir / "metadata.json", metadata)

    specs = build_trial_specs(config, experiment_names)
    rows: list[dict] = []
    total = len(specs)
    LOGGER.info("Running %d trials into %s", total, run_dir)
    for index, spec in enumerate(specs, start=1):
        rows.append(run_trial(config, spec))
        if index == 1 or index == total or index % 25 == 0:
            LOGGER.info("Completed %d/%d trials", index, total)

    trials = pd.DataFrame(rows)
    numeric_cols = trials.select_dtypes(include=[np.number]).columns
    trials[numeric_cols] = trials[numeric_cols].replace([np.inf, -np.inf], 1.0e30).fillna(0.0)
    summary = summarize_trials(trials)

    trials_path = run_dir / "data" / "trials.csv"
    summary_path = run_dir / "data" / "summary.csv"
    trials.to_csv(trials_path, index=False, encoding="utf-8")
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    failures = trials.loc[~trials["success"]]
    failures.to_csv(run_dir / "failures.csv", index=False, encoding="utf-8")

    metadata["finished_at_unix"] = time.time()
    metadata["trial_count"] = int(len(trials))
    metadata["summary_group_count"] = int(len(summary))
    metadata["output_files"] = {
        "trials": str(trials_path),
        "summary": str(summary_path),
    }
    write_json(run_dir / "metadata.json", metadata)
    return trials, summary
