"""Independent audit and descriptive analysis for a completed phase-1 run."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


KEYS = ["experiment", "level", "comparison_mode", "trial"]
GROUPS = ["experiment", "level", "comparison_mode", "target_type", "target_count", "plane_size_m", "sphere_diameter_m"]


def audit(root: Path) -> pd.DataFrame:
    raw = pd.read_csv(root / "raw_trials.csv", on_bad_lines="skip")
    dup = raw.loc[raw.duplicated(KEYS, keep=False)].copy()
    dup.to_csv(root / "duplicate_records.csv", index=False, encoding="utf-8")
    grouped = raw.groupby(KEYS[:-1], dropna=False)["trial"].agg(list).reset_index()
    grouped["expected_trials"] = 30
    grouped["actual_trials"] = grouped["trial"].map(len)
    grouped["missing_trials"] = grouped["trial"].map(lambda x: ";".join(map(str, sorted(set(range(30)) - set(x)))) )
    grouped["duplicate_trials"] = grouped["trial"].map(lambda x: len(x) - len(set(x)))
    merged = raw.groupby(KEYS[:-1], dropna=False).agg(success_trials=("success", "sum"), actual_trials=("trial", "size")).reset_index().merge(grouped.drop(columns="actual_trials"), on=KEYS[:-1])
    merged["failed_trials"] = merged["actual_trials"] - merged["success_trials"]
    merged["status"] = np.where((merged.actual_trials == 30) & (merged.duplicate_trials == 0), "complete", "incomplete")
    merged.to_csv(root / "condition_completeness.csv", index=False, encoding="utf-8")
    merged.loc[merged.status != "complete"].to_csv(root / "missing_trials.csv", index=False, encoding="utf-8")
    failures = raw.loc[~raw.success.fillna(False).astype(bool)].copy()
    failure_by = failures.groupby(["experiment", "level", "comparison_mode", "target_type", "message"], dropna=False).size().reset_index(name="failure_count")
    failure_by.to_csv(root / "failure_by_condition.csv", index=False, encoding="utf-8")
    descriptive = raw.groupby(GROUPS, dropna=False).agg(
        trials=("trial", "size"), success_rate=("success", "mean"), rotation_mean=("rotation_error_deg", "mean"), rotation_median=("rotation_error_deg", "median"), rotation_std=("rotation_error_deg", "std"), rotation_p95=("rotation_error_deg", lambda x: np.nanpercentile(x, 95)),
        translation_mean=("translation_error_mm", "mean"), translation_median=("translation_error_mm", "median"), translation_std=("translation_error_mm", "std"), translation_p95=("translation_error_mm", lambda x: np.nanpercentile(x, 95)),
        points_median=("natural_hit_count", "median"), condition_median=("scaled_condition_number", "median"), runtime_median_s=("runtime_s", "median"),
    ).reset_index()
    descriptive.to_csv(root / "descriptive_statistics.csv", index=False, encoding="utf-8")
    summary = pd.DataFrame([{"rows": len(raw), "unique_keys": len(raw.drop_duplicates(KEYS)), "duplicates": len(dup), "successes": int(raw.success.sum()), "failures": int((~raw.success).sum()), "finite_rotation": int(np.isfinite(raw.rotation_error_deg).sum()), "finite_translation": int(np.isfinite(raw.translation_error_mm).sum())}])
    summary.to_csv(root / "audit_summary.csv", index=False, encoding="utf-8")
    _plots(raw, root / "analysis_figures")
    _reports(root, summary.iloc[0], descriptive, failure_by)
    return summary


def _plots(raw: pd.DataFrame, folder: Path) -> None:
    folder.mkdir(exist_ok=True)
    for language in ("en", "zh"):
        plt.rcParams.update({"font.family": ["Times New Roman"] if language == "en" else ["SimHei", "Times New Roman"], "font.size": 18})
        for exp, parameter, label in [("target_count", "target_count", "Target count"), ("target_size", "plane_size_m", "Plane size (m)")]:
            for metric, color, ylabel in [("rotation_error_deg", "tab:blue", "Rotation error (deg)"), ("translation_error_mm", "tab:orange", "Translation error (mm)")]:
                d = raw[raw.experiment == exp]
                fig, ax = plt.subplots(figsize=(6, 6))
                levels = list(dict.fromkeys(d.level.astype(str)))
                if levels:
                    ax.boxplot([d[d.level.astype(str) == item][metric] for item in levels], tick_labels=levels, patch_artist=True, boxprops={"facecolor": color, "alpha": .3})
                else:
                    ax.text(.5, .5, "No data", ha="center", va="center")
                ax.set_xlabel("条件" if language == "zh" else parameter); ax.set_ylabel(ylabel if language == "en" else ("旋转误差 (deg)" if metric.startswith("rotation") else "平移误差 (mm)")); ax.tick_params(axis="x", rotation=55); fig.tight_layout()
                fig.savefig(folder / f"{exp}_{metric}_{language}.png", dpi=300, bbox_inches="tight"); plt.close(fig)


def _reports(root: Path, summary: pd.Series, descriptive: pd.DataFrame, failures: pd.DataFrame) -> None:
    best = descriptive.sort_values(["success_rate", "rotation_median", "translation_median"], ascending=[False, True, True]).head(10)
    for lang in ("zh", "en"):
        title = "Phase-1 标定场几何筛选分析" if lang == "zh" else "Phase-1 Calibration-field Geometry Screening Analysis"
        lines = [f"# {title}", "", "## Data audit", "", f"- Rows / unique keys: {summary.rows} / {summary.unique_keys}.", f"- Success / failure: {summary.successes} / {summary.failures}.", f"- Duplicate keys: {summary.duplicates}.", "", "## Descriptive results", ""]
        for row in best.itertuples(index=False): lines.append(f"- {row.experiment} {row.level} ({row.comparison_mode}): rotation median {row.rotation_median:.5g} deg, translation median {row.translation_median:.5g} mm, success {row.success_rate:.1%}.")
        lines += ["", "## Limitations", "", "- Conclusions are descriptive; failure-prone conditions must be interpreted with their success rates.", "- The raw trial data and machine-readable audit tables are the source of every reported value."]
        (root / f"report_{lang}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("output_dir", type=Path); args = parser.parse_args(); print(audit(args.output_dir).to_string(index=False))
