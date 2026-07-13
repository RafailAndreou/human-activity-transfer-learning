from __future__ import annotations

import re
from pathlib import Path


PKU_NAME = re.compile(
    r"^(?P<recording>\d+)_(?P<segment>\d+)_action_(?P<class_id>\d+)\.csv$"
)


def parse_pku_name(path: str | Path) -> dict[str, str | int]:
    name = Path(path).name
    match = PKU_NAME.match(name)
    if not match:
        raise ValueError(f"Unexpected PKU filename: {name}")
    values = match.groupdict()
    return {
        "recording_id": values["recording"],
        "segment_id": values["segment"],
        "class_id": int(values["class_id"]),
    }


def camera_from_folder(path: str | Path) -> str:
    name = Path(path).parent.name
    if name not in {"actionsL", "actionsM", "actionsR"}:
        raise ValueError(f"Cannot determine camera from folder {name}")
    return name[-1]


def sample_id(path: str | Path) -> str:
    parsed = parse_pku_name(path)
    camera = camera_from_folder(path)
    return f"{parsed['recording_id']}_{parsed['segment_id']}_A{parsed['class_id']:02d}_{camera}"

