"""Configuration loading and output directory helpers."""

from __future__ import annotations

import json
import os
import platform
import shutil
import stat
import sys
import time
from copy import deepcopy
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _deep_update(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        if key == "inherits":
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(profile: str = "default") -> dict:
    """Load a profile YAML and merge it with its inherited base."""

    config_dir = PROJECT_ROOT / "configs"
    path = config_dir / f"{profile}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown profile '{profile}': {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    inherits = data.get("inherits")
    if inherits:
        base_profile = Path(str(inherits)).stem
        base = load_config(base_profile)
        merged = _deep_update(base, data)
    else:
        merged = data
    merged["profile"] = profile
    return merged


def write_yaml(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)


def create_run_directory(profile: str, experiment_name: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"{profile}_{experiment_name}" if experiment_name else profile
    run_dir = PROJECT_ROOT / "outputs" / f"{stamp}_{suffix}"
    (run_dir / "data").mkdir(parents=True, exist_ok=True)
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    return run_dir


def _remove_readonly(func, path, _exc_info) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _safe_rmtree(path: Path) -> bool:
    outputs_root = (PROJECT_ROOT / "outputs").resolve()
    target = path.resolve()
    if not target.is_relative_to(outputs_root):
        raise ValueError(f"Refusing to remove path outside outputs: {target}")
    for attempt in range(4):
        try:
            shutil.rmtree(target, onerror=_remove_readonly)
            return True
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
        except OSError:
            time.sleep(0.25 * (attempt + 1))
    return False


def update_latest(run_dir: Path) -> Path:
    latest = PROJECT_ROOT / "outputs" / "latest"
    if latest.exists():
        if _safe_rmtree(latest):
            shutil.copytree(run_dir, latest)
            return latest
        try:
            shutil.copytree(run_dir, latest, dirs_exist_ok=True)
            return latest
        except OSError:
            return run_dir
    shutil.copytree(run_dir, latest)
    return latest


def package_versions() -> dict[str, Any]:
    packages = {}
    for name in ["numpy", "scipy", "pandas", "matplotlib", "PyYAML", "pytest"]:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
    }


def write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
