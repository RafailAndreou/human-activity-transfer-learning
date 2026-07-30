from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .paths import DEFAULT_MODEL_ASSET, mediapipe_safe_model_path


@dataclass
class PoseSequence:
    world: np.ndarray          # (frames, 33, 3), meters, interpolated
    image: np.ndarray          # (frames, 33, 3), normalized image coordinates
    visibility: np.ndarray     # (frames, 33)
    detected: np.ndarray       # (frames,)
    fps: float
    frame_width: int
    frame_height: int
    source: str = ""

    @property
    def frame_count(self) -> int:
        return len(self.world)


def _landmark_array(landmarks) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.asarray([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)
    visibility = np.asarray([getattr(p, "visibility", 1.0) or 0.0 for p in landmarks],
                            dtype=np.float32)
    return coordinates, visibility


def _interpolate_missing(values: np.ndarray, detected: np.ndarray) -> np.ndarray:
    output = values.copy()
    valid_frames = np.flatnonzero(detected)
    if not len(valid_frames):
        return np.zeros_like(output)
    all_frames = np.arange(len(output))
    flat = output.reshape(len(output), -1)
    for column in range(flat.shape[1]):
        flat[:, column] = np.interp(all_frames, valid_frames, flat[valid_frames, column])
    return flat.reshape(output.shape)


def extract_video(
    video_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_ASSET,
    min_detection_confidence: float = 0.5,
    min_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> PoseSequence:
    """Extract one person's 33 MediaPipe Pose landmarks from an MP4/video."""
    video_path, model_path = Path(video_path).resolve(), Path(model_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"MediaPipe model asset not found: {model_path}. See README.md."
        )
    model_path = mediapipe_safe_model_path(model_path)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    world_frames, image_frames, visibility_frames, detected = [], [], [], []
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=min_detection_confidence,
        min_pose_presence_confidence=min_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            frame_number = 0
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(round(frame_number * 1000.0 / fps))
                result = landmarker.detect_for_video(image, timestamp_ms)
                found = bool(result.pose_world_landmarks and result.pose_landmarks)
                detected.append(found)
                if found:
                    world, visibility = _landmark_array(result.pose_world_landmarks[0])
                    normalized, _ = _landmark_array(result.pose_landmarks[0])
                else:
                    world = np.zeros((33, 3), dtype=np.float32)
                    normalized = np.zeros((33, 3), dtype=np.float32)
                    visibility = np.zeros(33, dtype=np.float32)
                world_frames.append(world); image_frames.append(normalized)
                visibility_frames.append(visibility); frame_number += 1
    finally:
        capture.release()
    if not world_frames:
        raise ValueError(f"Video contains no readable frames: {video_path}")
    detected_array = np.asarray(detected, dtype=bool)
    if not detected_array.any():
        raise ValueError("MediaPipe did not detect a pose in any video frame")
    return PoseSequence(
        world=_interpolate_missing(np.asarray(world_frames), detected_array),
        image=_interpolate_missing(np.asarray(image_frames), detected_array),
        visibility=np.asarray(visibility_frames), detected=detected_array, fps=fps,
        frame_width=width, frame_height=height, source=str(video_path),
    )


def save_pose_sequence(sequence: PoseSequence, path: str | Path) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, world=sequence.world, image=sequence.image,
                        visibility=sequence.visibility, detected=sequence.detected,
                        fps=sequence.fps, frame_width=sequence.frame_width,
                        frame_height=sequence.frame_height, source=sequence.source)
    return path


def load_pose_sequence(path: str | Path) -> PoseSequence:
    with np.load(path, allow_pickle=False) as data:
        return PoseSequence(
            world=data["world"], image=data["image"], visibility=data["visibility"],
            detected=data["detected"], fps=float(data["fps"]),
            frame_width=int(data["frame_width"]), frame_height=int(data["frame_height"]),
            source=str(data["source"]),
        )
