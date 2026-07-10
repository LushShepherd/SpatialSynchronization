"""Command line interface for LiDAR-INS calibration simulation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lidar_ins_calib.config import create_run_directory, load_config, update_latest
from lidar_ins_calib.experiments import EXPERIMENT_ORDER, run_experiments
from lidar_ins_calib.plotting import generate_all_plots, generate_error_noise_plots
from lidar_ins_calib.reporting import generate_report


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def run_command(args: argparse.Namespace) -> None:
    config = load_config(args.profile)
    run_dir = create_run_directory(args.profile)
    run_experiments(config, run_dir)
    generate_all_plots(run_dir / "data" / "trials.csv")
    generate_report(run_dir / "data")
    latest = update_latest(run_dir)
    print(f"Run complete: {run_dir}")
    print(f"Latest output: {latest}")


def experiment_command(args: argparse.Namespace) -> None:
    if args.name not in EXPERIMENT_ORDER:
        raise SystemExit(f"Unknown experiment '{args.name}'. Valid names: {', '.join(EXPERIMENT_ORDER)}")
    config = load_config(args.profile)
    run_dir = create_run_directory(args.profile, args.name)
    run_experiments(config, run_dir, [args.name])
    generate_all_plots(run_dir / "data" / "trials.csv")
    generate_report(run_dir / "data")
    latest = update_latest(run_dir)
    print(f"Experiment complete: {run_dir}")
    print(f"Latest output: {latest}")


def plot_command(args: argparse.Namespace) -> None:
    outputs = generate_all_plots(Path(args.input))
    print("Generated figures:")
    for path in outputs:
        print(path)


def noise_plots_command(args: argparse.Namespace) -> None:
    outputs = generate_error_noise_plots(Path(args.input))
    print("Generated requested error-noise figures:")
    for path in outputs:
        print(path)


def report_command(args: argparse.Namespace) -> None:
    path = generate_report(Path(args.input))
    print(f"Generated report: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LiDAR-INS spatial extrinsic calibration simulation")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run all experiments")
    run.add_argument("--profile", default="smoke", choices=["smoke", "standard", "publication"])
    run.set_defaults(func=run_command)

    experiment = sub.add_parser("experiment", help="Run one experiment")
    experiment.add_argument("--name", required=True, choices=EXPERIMENT_ORDER)
    experiment.add_argument("--profile", default="smoke", choices=["smoke", "standard", "publication"])
    experiment.set_defaults(func=experiment_command)

    plot = sub.add_parser("plot", help="Regenerate plots from trials.csv")
    plot.add_argument("--input", required=True)
    plot.set_defaults(func=plot_command)

    noise_plots = sub.add_parser("noise-plots", help="Generate requested error-noise box and axis line plots")
    noise_plots.add_argument("--input", required=True)
    noise_plots.set_defaults(func=noise_plots_command)

    report = sub.add_parser("report", help="Regenerate Chinese report from an output data directory")
    report.add_argument("--input", required=True)
    report.set_defaults(func=report_command)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    args.func(args)


if __name__ == "__main__":
    main()
