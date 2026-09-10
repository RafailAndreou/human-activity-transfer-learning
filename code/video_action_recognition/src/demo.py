from __future__ import annotations

import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .constants import MEDIAPIPE_CONNECTIONS
from .extraction import PoseSequence, _interpolate_missing, _landmark_array, extract_video
from .mapping import mediapipe_to_pku
from .paths import DEFAULT_CHECKPOINT, DEFAULT_MODEL_ASSET, mediapipe_safe_model_path
from .predictor import ActionPredictor, ActionPrediction
from .representation import create_training_image
from .visualization import SkeletonRenderer


def analyze_video(video_path: str | Path, model_asset: str | Path = DEFAULT_MODEL_ASSET,
                  checkpoint: str | Path = DEFAULT_CHECKPOINT,
                  device: str | None = None):
    pose = extract_video(video_path, model_asset)
    pku = mediapipe_to_pku(pose)
    training_image = create_training_image(pku)
    predictions = ActionPredictor(checkpoint, device).predict(training_image)
    return pose, pku, training_image, predictions


def run_demo(video_path: str | Path, output: str | Path | None = None,
             show: bool = True, model_asset: str | Path = DEFAULT_MODEL_ASSET,
             checkpoint: str | Path = DEFAULT_CHECKPOINT,
             device: str | None = None) -> list[ActionPrediction]:
    video_path = Path(video_path).resolve()
    pose, pku, _, predictions = analyze_video(video_path, model_asset, checkpoint, device)
    best = predictions[0]
    capture = cv2.VideoCapture(str(video_path))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    renderer = SkeletonRenderer(pku, width, height)
    writer = None
    if output:
        output = Path(output).resolve(); output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), pose.fps,
                                 (width * 2, height + 64))
        if not writer.isOpened():
            raise ValueError(f"Cannot create output video: {output}")
    title = f"Action: {best.name}   Confidence: {best.confidence:.1%}"
    frame_number = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            skeleton = renderer.render(frame_number)
            if skeleton.shape[:2] != frame.shape[:2]:
                skeleton = cv2.resize(skeleton, (width, height))
            combined = np.hstack((frame, skeleton))
            banner = np.full((64, width * 2, 3), 20, dtype=np.uint8)
            cv2.putText(banner, title, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (80, 230, 255), 2, cv2.LINE_AA)
            display = np.vstack((banner, combined))
            if writer:
                writer.write(display)
            if show:
                cv2.imshow("MediaPipe Action Recognition - ESC to close", display)
                key = cv2.waitKey(max(1, round(1000 / pose.fps))) & 0xFF
                if key == 27:
                    break
            frame_number += 1
    finally:
        capture.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    return predictions


def _draw_live_pose(frame: np.ndarray, landmarks, visibility_threshold: float = 0.5) -> None:
    height, width = frame.shape[:2]
    points = [(int(p.x * width), int(p.y * height)) for p in landmarks]
    visible = [getattr(p, "visibility", 1.0) >= visibility_threshold for p in landmarks]
    for start, end in MEDIAPIPE_CONNECTIONS:
        if visible[start] and visible[end]:
            cv2.line(frame, points[start], points[end], (80, 220, 255), 2,
                     cv2.LINE_AA)
    for point, is_visible in zip(points, visible):
        if is_visible:
            cv2.circle(frame, point, 4, (30, 120, 255), -1, cv2.LINE_AA)


def _smooth_prediction(
    history: deque[list[ActionPrediction]],
) -> ActionPrediction | None:
    if len(history) < 3:
        return None
    winners = [predictions[0] for predictions in history]
    class_id, votes = Counter(item.class_id for item in winners).most_common(1)[0]
    if votes / len(winners) < 0.6:
        return None
    matches = [item for item in winners if item.class_id == class_id]
    return ActionPrediction(
        class_id=class_id,
        name=matches[0].name,
        # Include disagreement rather than averaging only the winning frames.
        confidence=sum(item.confidence for item in matches) / len(winners),
    )


def run_live_demo(
    camera_index: int = 0,
    model_asset: str | Path = DEFAULT_MODEL_ASSET,
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    device: str | None = None,
    window_seconds: float = 3.0,
    prediction_interval: float = 0.5,
    confidence_threshold: float = 0.35,
) -> None:
    """Predict actions continuously from a webcam until Escape is pressed."""
    model_path = Path(model_asset).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe model asset not found: {model_path}")
    model_path = mediapipe_safe_model_path(model_path)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    capture = cv2.VideoCapture(camera_index, backend)
    if not capture.isOpened():
        raise ValueError(f"Cannot open camera {camera_index}")

    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = max(30, round(fps * window_seconds))
    min_frames = max(15, round(fps))
    world_frames: deque[np.ndarray] = deque(maxlen=max_frames)
    image_frames: deque[np.ndarray] = deque(maxlen=max_frames)
    visibility_frames: deque[np.ndarray] = deque(maxlen=max_frames)
    detected_frames: deque[bool] = deque(maxlen=max_frames)
    prediction_history: deque[list[ActionPrediction]] = deque(maxlen=5)
    try:
        predictor = ActionPredictor(checkpoint, device)
    except Exception:
        capture.release()
        raise
    prediction: ActionPrediction | None = None
    last_prediction_at = 0.0
    started_at = time.perf_counter()
    previous_timestamp = -1

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = max(
                    previous_timestamp + 1,
                    int((time.perf_counter() - started_at) * 1000),
                )
                previous_timestamp = timestamp_ms
                result = landmarker.detect_for_video(image, timestamp_ms)
                found = bool(result.pose_world_landmarks and result.pose_landmarks)
                detected_frames.append(found)
                if found:
                    world, visibility = _landmark_array(result.pose_world_landmarks[0])
                    normalized, _ = _landmark_array(result.pose_landmarks[0])
                    _draw_live_pose(frame, result.pose_landmarks[0])
                else:
                    world = np.zeros((33, 3), dtype=np.float32)
                    normalized = np.zeros((33, 3), dtype=np.float32)
                    visibility = np.zeros(33, dtype=np.float32)
                world_frames.append(world)
                image_frames.append(normalized)
                visibility_frames.append(visibility)

                now = time.perf_counter()
                # Never keep an old action visible after tracking is lost.
                if not found:
                    prediction = None
                    prediction_history.clear()
                    world_frames.clear()
                    image_frames.clear()
                    visibility_frames.clear()
                    detected_frames.clear()
                enough_pose = found and sum(detected_frames) >= min_frames
                if (len(world_frames) >= min_frames and enough_pose
                        and now - last_prediction_at >= prediction_interval):
                    detected = np.asarray(detected_frames, dtype=bool)
                    sequence = PoseSequence(
                        world=_interpolate_missing(np.asarray(world_frames), detected),
                        image=_interpolate_missing(np.asarray(image_frames), detected),
                        visibility=np.asarray(visibility_frames),
                        detected=detected,
                        fps=fps,
                        frame_width=width,
                        frame_height=height,
                        source=f"camera:{camera_index}",
                    )
                    model_image = create_training_image(mediapipe_to_pku(sequence))
                    prediction_history.append(predictor.predict(model_image))
                    prediction = _smooth_prediction(prediction_history)
                    last_prediction_at = now

                if prediction is None:
                    status = ("Uncertain / stabilizing..." if prediction_history
                              else "Collecting movement...") if found else "No pose detected"
                    color = (80, 220, 255)
                elif prediction.confidence < confidence_threshold:
                    status = f"Uncertain: {prediction.name} ({prediction.confidence:.1%})"
                    color = (0, 180, 255)
                else:
                    status = f"{prediction.name} ({prediction.confidence:.1%})"
                    color = (80, 255, 120)
                cv2.rectangle(frame, (0, 0), (width, 86), (20, 20, 20), -1)
                cv2.putText(frame, status, (18, 37), cv2.FONT_HERSHEY_SIMPLEX,
                            0.75, color, 2, cv2.LINE_AA)
                buffered = len(world_frames) / fps
                cv2.putText(frame, f"Live camera {camera_index} | buffer {buffered:.1f}s | ESC to exit",
                            (18, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                            (220, 220, 220), 1, cv2.LINE_AA)
                cv2.imshow("Live Action Recognition", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()

