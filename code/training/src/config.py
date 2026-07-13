from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


TRAINING_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path).resolve() if path else TRAINING_ROOT / "config.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["_config_path"] = config_path
    config["_root"] = config_path.parent
    return config


def resolve_path(config: dict[str, Any], key: str) -> Path:
    value = Path(config[key])
    return value if value.is_absolute() else (config["_root"] / value).resolve()


def ensure_output_dirs(config: dict[str, Any]) -> None:
    for key in ("manifest_dir", "generated_dir", "report_dir",
                "checkpoint_dir", "export_dir"):
        resolve_path(config, key).mkdir(parents=True, exist_ok=True)
    (resolve_path(config, "report_dir") / "figures").mkdir(exist_ok=True)
    (resolve_path(config, "report_dir") / "predictions").mkdir(exist_ok=True)

