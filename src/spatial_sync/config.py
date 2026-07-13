"""YAML configuration resolution, validation, and output helpers."""

from __future__ import annotations

import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def deep_update(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if key == "inherits":
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolve_config(path: str | Path, *, _validate: bool = True) -> dict:
    """Load a YAML config and recursively merge relative ``inherits`` entries."""

    cfg_path = _resolve_path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    inherited: dict[str, Any] = {}
    inherits = data.get("inherits")
    if inherits:
        entries = inherits if isinstance(inherits, list) else [inherits]
        for entry in entries:
            parent = resolve_config((cfg_path.parent / str(entry)).resolve(), _validate=False)
            inherited = deep_update(inherited, parent)
    merged = deep_update(inherited, data)
    merged["_config_path"] = str(cfg_path)
    if _validate:
        validate_config(merged)
    return merged


def validate_config(config: dict) -> None:
    required = ["seed", "extrinsic_true", "scanner", "targets", "poses", "noise", "dataset", "optimization", "observability", "run"]
    for key in required:
        if key not in config:
            raise ValueError(f"Missing required config section: {key}")
    _reject_excluded_sources(config)
    scanner = config["scanner"]
    if float(scanner["scan_duration_s"]) <= 0.0:
        raise ValueError("scanner.scan_duration_s must be positive.")
    for section, key in [("scanner", "horizontal_interval_deg"), ("scanner", "vertical_interval_deg")]:
        if float(config[section][key]) <= 0.0:
            raise ValueError(f"{section}.{key} must be positive.")
    if int(config["run"].get("trials_per_level", 1)) < 1:
        raise ValueError("run.trials_per_level must be at least one.")
    if int(config["dataset"].get("min_valid_points", 6)) < 6:
        raise ValueError("dataset.min_valid_points must be at least six.")
    if int(config["dataset"].get("absolute_execution_minimum", config["dataset"].get("min_valid_points", 6))) < 1:
        raise ValueError("dataset.absolute_execution_minimum must be positive.")
    if int(config["dataset"].get("required_jacobian_rank", 6)) != 6:
        raise ValueError("dataset.required_jacobian_rank must equal the six extrinsic degrees of freedom.")


def write_yaml(path: Path, data: dict) -> None:
    payload = {key: value for key, value in data.items() if not str(key).startswith("_")}
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)


def write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def create_run_directory(config: dict, label: str) -> Path:
    root = PROJECT_ROOT / str(config["run"].get("output_root", "outputs"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root / f"{stamp}_{label}"
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    return run_dir


def update_latest(run_dir: Path) -> Path:
    latest = run_dir.parent / "latest"
    if latest.exists():
        _safe_rmtree(latest)
    shutil.copytree(run_dir, latest)
    return latest


def package_versions() -> dict[str, Any]:
    names = ["numpy", "scipy", "pandas", "matplotlib", "PyYAML", "pytest"]
    packages: dict[str, str] = {}
    for name in names:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
    }


def provenance(config: dict) -> dict:
    return {
        "config_path": config.get("_config_path", ""),
        "created_at_unix": time.time(),
        "git_commit": _git_commit(),
        "versions": package_versions(),
    }


def _resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def _reject_excluded_sources(config: dict) -> None:
    excluded = config.get("excluded_uncertainty_sources", {})
    bad = [key for key, value in excluded.items() if bool(value)]
    if bad:
        raise ValueError(f"First-stage excluded uncertainty sources must be disabled: {bad}")


def _remove_readonly(func, path, _exc_info) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _safe_rmtree(path: Path) -> None:
    outputs_root = (PROJECT_ROOT / "outputs").resolve()
    target = path.resolve()
    if not target.is_relative_to(outputs_root):
        raise ValueError(f"Refusing to delete outside outputs: {target}")
    shutil.rmtree(target, onerror=_remove_readonly)


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip()
