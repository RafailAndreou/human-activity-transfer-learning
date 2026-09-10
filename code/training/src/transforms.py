from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .skeleton_io import normalize_sequence, temporal_resample


REPRESENTATIONS = ("xyz", "motion", "fft")


def representation_array(sequence: np.ndarray, representation: str = "xyz",
                         time_steps: int = 224) -> np.ndarray:
    """Return a documented position, motion or frequency representation."""
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation}")
    values = temporal_resample(normalize_sequence(sequence), time_steps)
    if representation == "xyz":
        return values
    if representation == "motion":
        valid = np.any(values != 0, axis=-1)
        motion = np.zeros_like(values)
        jointly_valid = valid[1:] & valid[:-1]
        motion[1:] = np.where(
            jointly_valid[..., None], values[1:] - values[:-1], 0.0)
        return motion
    # Real FFT along time. log1p compresses the large dynamic range; magnitude
    # intentionally discards phase and therefore absolute temporal alignment.
    return np.log1p(np.abs(np.fft.rfft(values, axis=0))).astype(np.float32)


def sequence_values(sequence: np.ndarray, representation: str = "xyz",
                    time_steps: int = 224) -> list[np.ndarray]:
    represented = representation_array(sequence, representation, time_steps)
    return [represented[..., axis][represented[..., axis] != 0] for axis in range(3)]


def representation_directory(base: Path, representation: str) -> Path:
    """Keep the established XYZ location and isolate alternative images."""
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {representation}")
    return base if representation == "xyz" else base.with_name(f"{base.name}_{representation}")


def normalization_path(manifest_dir: Path, representation: str) -> Path:
    name = "normalization.json" if representation == "xyz" else f"normalization_{representation}.json"
    return manifest_dir / name


def save_normalization(path: Path, low: np.ndarray, high: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"low": low.tolist(), "high": high.tolist()}, indent=2),
                    encoding="utf-8")


def load_normalization(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(values["low"], dtype=np.float32), np.asarray(values["high"], dtype=np.float32)


def skeleton_image(sequence: np.ndarray, low: np.ndarray, high: np.ndarray,
                   time_steps: int = 224, output_size: int = 224,
                   representation: str = "xyz") -> Image.Image:
    sequence = representation_array(sequence, representation, time_steps)
    missing = ~np.any(sequence != 0, axis=-1)
    represented_steps = len(sequence)
    # time, people, joints, xyz -> people*joints, time, xyz
    image = sequence.transpose(1, 2, 0, 3).reshape(50, represented_steps, 3)
    scaled = (image - low.reshape(1, 1, 3)) / np.maximum(
        high - low, 1e-6
    ).reshape(1, 1, 3)
    pixels = np.rint(np.clip(scaled, 0, 1) * 255).astype(np.uint8)
    pixels[missing.transpose(1, 2, 0).reshape(50, represented_steps)] = 0
    return Image.fromarray(pixels, "RGB").resize((output_size, output_size), Image.Resampling.BILINEAR)
