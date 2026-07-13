"""Command-line interface for the static calibration simulator."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from spatial_sync.config import resolve_config
from spatial_sync.experiments import run_experiment_config, run_suite_config
from spatial_sync.metrics import rank_factors, summarize_trials
from spatial_sync.model_checks import write_model_check_outputs
from spatial_sync.plotting import generate_all_plots
from spatial_sync.reporting import generate_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spatial_sync")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)
    _path_cmd(sub, "validate-config", "Validate and resolve a YAML config.")
    _path_cmd(sub, "test-model", "Run deterministic physical-model checks.")
    _path_cmd(sub, "run", "Run one experiment config.")
    run_suite = sub.add_parser("run-suite", help="Run a suite config.")
    run_suite.add_argument("path")
    run_suite.add_argument("--output-dir")
    run_suite.add_argument("--no-latest", action="store_true")
    phase = sub.add_parser("run-phase1", help="Run phase-1 geometry screening.")
    phase.add_argument("path")
    phase.add_argument("--experiment", choices=["type", "count", "size"])
    phase.add_argument("--condition", help="Run one named phase-1 condition, e.g. plane_only or 6_sphere.")
    phase.add_argument("--trials", type=int)
    phase.add_argument("--mode", action="append", choices=["same_scans", "equal_valid_points"])
    phase.add_argument("--output-dir")
    phase.add_argument("--resume", action="store_true")
    finalize_phase = sub.add_parser("finalize-phase1", help="Regenerate phase-1 summaries, figures, and reports.")
    finalize_phase.add_argument("path")
    point = sub.add_parser("run-points-per-target", help="Run the 4--60 valid-points-per-target sensitivity experiment.")
    point.add_argument("path")
    point.add_argument("--trials", type=int)
    point.add_argument("--output-dir", required=True)
    point.add_argument("--resume", action="store_true")
    point.add_argument("--expand-key-conditions", action="store_true")
    finalize_point = sub.add_parser("finalize-points-per-target", help="Regenerate points-per-target analyses and reports.")
    finalize_point.add_argument("path")
    backfill_point = sub.add_parser("backfill-point-components", help="Replay formal trials to derive component errors.")
    backfill_point.add_argument("config")
    backfill_point.add_argument("output_dir")
    backfill_point.add_argument("--no-resume", action="store_true")
    _path_cmd(sub, "summarize", "Recompute summaries for an output directory.")
    _path_cmd(sub, "plot", "Regenerate figures for an output directory.")
    _path_cmd(sub, "report", "Regenerate report for an output directory.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper()), format="%(levelname)s %(message)s")

    if args.command == "validate-config":
        config = resolve_config(args.path)
        print(f"valid: {config.get('_config_path', args.path)}")
        return 0
    if args.command == "test-model":
        config = resolve_config(args.path)
        output = write_model_check_outputs(config)
        print(f"model verification passed: {output}")
        return 0
    if args.command == "run":
        config = resolve_config(args.path)
        output = run_experiment_config(config)
        print(f"run complete: {output}")
        return 0
    if args.command == "run-suite":
        output = run_suite_config(
            args.path,
            run_dir=Path(args.output_dir) if args.output_dir else None,
            update_latest_link=not args.no_latest,
        )
        print(f"suite complete: {output}")
        return 0
    if args.command == "run-phase1":
        from spatial_sync.phase1 import run_phase1
        output = run_phase1(resolve_config(args.path), selected=args.experiment, condition_label=args.condition, trials=args.trials, modes=args.mode, run_dir=Path(args.output_dir) if args.output_dir else None, resume=args.resume)
        print(f"phase-1 complete: {output}")
        return 0
    if args.command == "finalize-phase1":
        from spatial_sync.phase1 import finalize_phase1
        output = finalize_phase1(Path(args.path))
        print(f"phase-1 finalized: {output}")
        return 0
    if args.command == "run-points-per-target":
        from spatial_sync.point_count import run_points_per_target
        output = run_points_per_target(resolve_config(args.path), run_dir=Path(args.output_dir), trials=args.trials, resume=args.resume, expansion_only=args.expand_key_conditions)
        print(f"points-per-target complete: {output}")
        return 0
    if args.command == "finalize-points-per-target":
        from spatial_sync.point_count import finalize_points_per_target
        output = finalize_points_per_target(Path(args.path))
        print(f"points-per-target finalized: {output}")
        return 0
    if args.command == "backfill-point-components":
        from spatial_sync.point_count import backfill_component_metrics
        output = backfill_component_metrics(resolve_config(args.config), Path(args.output_dir), resume=not args.no_resume)
        print(f"point-count components: {output}")
        return 0
    if args.command == "summarize":
        import pandas as pd

        root = Path(args.path)
        trials = pd.read_csv(root / "trials.csv")
        summary = summarize_trials(trials)
        summary.to_csv(root / "summaries.csv", index=False, encoding="utf-8")
        ranking = rank_factors(summary)
        ranking.to_csv(root / "factor_rankings.csv", index=False, encoding="utf-8")
        print(f"summarized: {root}")
        return 0
    if args.command == "plot":
        paths = generate_all_plots(Path(args.path))
        print(f"plots: {len(paths)}")
        return 0
    if args.command == "report":
        output = generate_report(Path(args.path))
        print(f"report: {output}")
        return 0
    raise AssertionError(args.command)


def _path_cmd(sub, name: str, help_text: str) -> None:
    cmd = sub.add_parser(name, help=help_text)
    cmd.add_argument("path")


if __name__ == "__main__":
    raise SystemExit(main())
