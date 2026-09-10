from __future__ import annotations

import numpy as np

from .extraction import PoseSequence


def mediapipe_to_pku(sequence: PoseSequence | np.ndarray) -> np.ndarray:
    """Map MediaPipe's 33 world landmarks to PKU's (frames, 2, 25, 3)."""
    source = sequence.world if isinstance(sequence, PoseSequence) else np.asarray(sequence)
    if source.ndim != 3 or source.shape[1:] != (33, 3):
        raise ValueError(f"Expected (frames, 33, 3), got {source.shape}")

    # Legacy mapping: retain X, invert Y/Z. This conversion is NOT yet
    # validated across capture systems. Kinect camera X grows to sensor-left;
    # compare labelled camera sequences before changing this convention.
    mp_world = source.astype(np.float32, copy=True)
    mp_world[..., 1:] *= -1
    target = np.zeros((len(source), 2, 25, 3), dtype=np.float32)
    body = target[:, 0]
    hip_center = (mp_world[:, 23] + mp_world[:, 24]) / 2
    shoulder_center = (mp_world[:, 11] + mp_world[:, 12]) / 2
    head = (mp_world[:, 7] + mp_world[:, 8] + mp_world[:, 0]) / 3

    body[:, 0] = hip_center
    body[:, 1] = hip_center * 0.5 + shoulder_center * 0.5
    body[:, 20] = shoulder_center
    body[:, 2] = shoulder_center * 0.75 + head * 0.25
    body[:, 3] = head
    direct = {
        4: 11, 5: 13, 6: 15, 7: 19,
        8: 12, 9: 14, 10: 16, 11: 20,
        12: 23, 13: 25, 14: 27, 15: 31,
        16: 24, 17: 26, 18: 28, 19: 32,
        21: 19, 22: 21, 23: 20, 24: 22,
    }
    for pku_joint, mediapipe_joint in direct.items():
        body[:, pku_joint] = mp_world[:, mediapipe_joint]
    return target

