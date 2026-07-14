from __future__ import annotations

from pathlib import Path

import numpy as np


PEOPLE = 2
JOINTS = 25
COORDINATES = 3
EXPECTED_COLUMNS = PEOPLE * JOINTS * COORDINATES


def load_skeleton(path: str | Path) -> np.ndarray:
    data = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    if data.shape[1] != EXPECTED_COLUMNS:
        raise ValueError(f"{path}: expected 150 columns, found {data.shape[1]}")
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: contains NaN or infinite values")
    return data.reshape(-1, PEOPLE, JOINTS, COORDINATES)


def people_count(sequence: np.ndarray) -> int:
    return int(sum(np.any(sequence[:, person] != 0) for person in range(PEOPLE)))


def normalize_sequence(sequence: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Root-center/scale bodies while retaining person-2 interaction offset."""
    output = sequence.astype(np.float32, copy=True)
    present = [np.any(output[:, person] != 0) for person in range(PEOPLE)]
    if not present[0] and not present[1]:
        return output

    reference = 0 if present[0] else 1
    roots = output[:, reference, 0].copy()
    valid_roots = np.any(roots != 0, axis=1)
    fallback_root = np.median(roots[valid_roots], axis=0) if valid_roots.any() else 0
    roots[~valid_roots] = fallback_root

    # Shoulder-to-hip distances provide a stable per-sequence body scale.
    torso = np.linalg.norm(output[:, reference, 20] - output[:, reference, 0], axis=1)
    torso = torso[torso > epsilon]
    scale = float(np.median(torso)) if len(torso) else 1.0
    scale = max(scale, epsilon)

    for person in range(PEOPLE):
        valid_joints = np.any(output[:, person] != 0, axis=-1)
        centered = (output[:, person] - roots[:, None, :]) / scale
        output[:, person] = np.where(valid_joints[..., None], centered, 0.0)
    return output


def temporal_resample(sequence: np.ndarray, steps: int) -> np.ndarray:
    if len(sequence) == steps:
        return sequence.copy()
    old_time = np.linspace(0.0, 1.0, len(sequence))
    new_time = np.linspace(0.0, 1.0, steps)
    flat = sequence.reshape(len(sequence), -1)
    result = np.empty((steps, flat.shape[1]), dtype=np.float32)
    for column in range(flat.shape[1]):
        result[:, column] = np.interp(new_time, old_time, flat[:, column])
    return result.reshape(steps, PEOPLE, JOINTS, COORDINATES)

