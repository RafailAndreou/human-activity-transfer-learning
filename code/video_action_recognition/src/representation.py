from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .paths import DEFAULT_NORMALIZATION, PROJECT_ROOT

CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.src.transforms import load_normalization, skeleton_image


def create_training_image(
    pku_coordinates: np.ndarray,
    normalization_path: str | Path = DEFAULT_NORMALIZATION,
    time_steps: int = 224,
    output_size: int = 224,
) -> Image.Image:
    """Create exactly the XYZ image representation used to train ResNet."""
    coordinates = np.asarray(pku_coordinates, dtype=np.float32)
    if coordinates.ndim != 4 or coordinates.shape[1:] != (2, 25, 3):
        raise ValueError(f"Expected (frames, 2, 25, 3), got {coordinates.shape}")
    low, high = load_normalization(Path(normalization_path))
    return skeleton_image(coordinates, low, high, time_steps, output_size)


def save_training_image(pku_coordinates: np.ndarray, output: str | Path,
                        normalization_path: str | Path = DEFAULT_NORMALIZATION) -> Path:
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    create_training_image(pku_coordinates, normalization_path).save(output)
    return output
