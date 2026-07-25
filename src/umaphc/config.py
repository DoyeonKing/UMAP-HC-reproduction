from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    config["_config_path"] = str(config_path)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = ("project", "data", "segmentation", "embedding", "clustering")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Missing configuration sections: {missing}")
    h5_path = Path(config["data"]["h5_path"])
    if not h5_path.is_absolute():
        raise ValueError("data.h5_path must be absolute to preserve the source boundary")
    project_root = Path(config["project"]["root"]).resolve()
    if project_root.name != "UMAP-HC-reproduction":
        raise ValueError(f"Unexpected isolated project root: {project_root}")


def with_overrides(config: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    result = deepcopy(config)
    for dotted_key, value in overrides.items():
        target = result
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
    validate_config(result)
    return result


def dump_config(config: dict[str, Any], path: str | Path) -> None:
    clean = {key: value for key, value in config.items() if not key.startswith("_")}
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(clean, handle, allow_unicode=True, sort_keys=False)

