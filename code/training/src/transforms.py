from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .skeleton_io import normalize_sequence, temporal_resample


def sequence_values(sequence: np.ndarray) -> list[np.ndarray]:
    normalized = normalize_sequence(sequence)
    return [normalized[..., axis][normalized[..., axis] != 0] for axis in range(3)]


def save_normalization(path: Path, low: np.ndarray, high: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"low": low.tolist(), "high": high.tolist()}, indent=2),
                    encoding="utf-8")


def load_normalization(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(values["low"], dtype=np.float32), np.asarray(values["high"], dtype=np.float32)


def skeleton_image(sequence: np.ndarray, low: np.ndarray, high: np.ndarray,
                   time_steps: int = 224, output_size: int = 224) -> Image.Image:
    sequence = temporal_resample(normalize_sequence(sequence), time_steps)
    missing = ~np.any(sequence != 0, axis=-1)
    # time, people, joints, xyz -> people*joints, time, xyz
    image = sequence.transpose(1, 2, 0, 3).reshape(50, time_steps, 3)
    scaled = (image - low.reshape(1, 1, 3)) / np.maximum(
        high - low, 1e-6
    ).reshape(1, 1, 3)
    pixels = np.rint(np.clip(scaled, 0, 1) * 255).astype(np.uint8)
    pixels[missing.transpose(1, 2, 0).reshape(50, time_steps)] = 0
    return Image.fromarray(pixels, "RGB").resize((output_size, output_size), Image.Resampling.BILINEAR)
