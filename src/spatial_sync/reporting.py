"""Markdown report generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from spatial_sync.plotting import FIGURE_NAMES, check_required_fonts


def generate_report(run_dir: Path) -> Path:
    trials = pd.read_csv(run_dir / "trials.csv")
    summaries = pd.read_csv(run_dir / "summaries.csv")
    fonts = check_required_fonts()
    best_rot = summaries.loc[summaries["rotation_error_deg_median"].idxmin()] if len(summaries) else None
    best_trans = summaries.loc[summaries["translation_error_mm_median"].idxmin()] if len(summaries) else None
    lines = [
        "# Static LiDAR-INS Spatial Calibration Report",
        "",
        "## Completed Work",
        "",
        "- Generated LiDAR observations by raster rays, physical beam-pointing noise, analytic target intersections, and range noise.",
        "- Generated raw 200 Hz INS samples during each complete static scan and averaged position and attitude on SO(3).",
        "- Estimated LiDAR-to-INS rotation and translation with nonlinear least squares using known target associations.",
        "- Wrote trial rows, summaries, failures, observability diagnostics, ray records, hit records, figures, and provenance.",
        "",
        "## Coordinate Conventions",
        "",
        "- Active column-vector rotations.",
        "- `R_IL` maps LiDAR coordinates into INS coordinates.",
        "- `R_WI` maps INS coordinates into world coordinates.",
        "- `p_W = R_WI @ (R_IL @ p_L + t_IL) + t_WI`.",
        "- Euler configuration values use SciPy `xyz` order in degrees; translations are meters.",
        "",
        "## Numerical Summary",
        "",
        f"- Trials: {len(trials)}.",
        f"- Summary groups: {len(summaries)}.",
        f"- Successful trials: {int(trials['success'].sum())}.",
        f"- Failed or degenerate trials: {int((~trials['success']).sum())}.",
    ]
    if best_rot is not None:
        lines.append(f"- Lowest median rotation error: {best_rot['rotation_error_deg_median']:.6g} deg at level `{best_rot['level']}`.")
    if best_trans is not None:
        lines.append(f"- Lowest median translation error: {best_trans['translation_error_mm_median']:.6g} mm at level `{best_trans['level']}`.")
    failures_path = run_dir / "failures.csv"
    if failures_path.exists():
        failures = pd.read_csv(failures_path)
    else:
        failures = pd.DataFrame()
    if len(failures):
        failed_groups = failures.groupby(["experiment", "level", "message"], dropna=False).size().reset_index(name="count")
        lines.extend(["", "## Failure Diagnosis", ""])
        for row in failed_groups.itertuples(index=False):
            lines.append(
                f"- {row.experiment} level `{row.level}`: {int(row.count)} failed trials; {row.message}."
            )
    lines.extend(
        [
            "",
            "## Font Verification",
            "",
            f"- SimHei available: {fonts['SimHei']}.",
            f"- Times New Roman available: {fonts['Times New Roman']}.",
            "",
            "## Figures",
            "",
        ]
    )
    for name in FIGURE_NAMES:
        lines.append(f"- ![]({Path('figures') / name})")
    lines.extend(
        [
            "",
            "## Known Limitations",
            "",
            "- First-stage uncertainty sources remain disabled: timing offset, outliers, INS bias, random walk, and target-survey uncertainty.",
            "- Robust losses are intentionally not interpreted as outlier robustness because no outlier model is active.",
            "- `rays.csv` and `hits.csv` record the first trial in the run for traceability; trial-level counts are stored for every trial.",
            "",
            "## Follow-up Check",
            "",
            "Review the sphere-radius visibility threshold before treating small-sphere conditions as usable calibration scenes.",
            "",
        ]
    )
    output = run_dir / "report.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    return output
