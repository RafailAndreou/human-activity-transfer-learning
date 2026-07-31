from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .extraction import extract_video
from .mapping import mediapipe_to_pku
from .paths import DEFAULT_CHECKPOINT, DEFAULT_MODEL_ASSET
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

