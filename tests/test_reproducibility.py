from pathlib import Path

import numpy as np
import pandas as pd

from lidar_ins_calib.config import load_config
from lidar_ins_calib.experiments import build_trial_specs, run_experiments
from lidar_ins_calib.plotting import FIGURE_NAMES, generate_all_plots
from lidar_ins_calib.reporting import generate_report


def test_trial_count_matches_smoke_config():
    config = load_config("smoke")
    specs = build_trial_specs(config)
    level_count = sum(len(exp["levels"]) for exp in config["experiments"].values())
    assert len(specs) == level_count * config["run"]["repeats"]


def test_smoke_end_to_end_outputs(tmp_path: Path):
    config = load_config("smoke")
    run_dir = tmp_path / "smoke_run"
    trials, summary = run_experiments(config, run_dir)
    figures = generate_all_plots(run_dir / "data" / "trials.csv")
    report = generate_report(run_dir / "data")

    trials_path = run_dir / "data" / "trials.csv"
    summary_path = run_dir / "data" / "summary.csv"
    assert trials_path.exists()
    assert summary_path.exists()
    assert len(trials) == len(build_trial_specs(config))
    assert len(summary) == sum(len(exp["levels"]) for exp in config["experiments"].values())

    csv_trials = pd.read_csv(trials_path)
    numeric = csv_trials.select_dtypes(include=[np.number])
    assert np.isfinite(numeric.to_numpy()).all()

    for path in figures:
        assert path.name in FIGURE_NAMES
        assert path.exists()
        assert path.stat().st_size > 0

    text = report.read_text(encoding="utf-8")
    assert "本次运行共完成" in text
    assert "旋转误差均值" in text
