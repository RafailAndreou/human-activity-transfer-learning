from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from uuid import uuid4

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.constants import ACTION_NAMES
from src.extraction import _landmark_array
from src.mapping import mediapipe_to_pku
from src.paths import DEFAULT_MODEL_ASSET, mediapipe_safe_model_path
from src.representation import create_training_image
from src.timed_recording import build_timed_pose_sequence
from src.webcam_dataset import append_webcam_row


DEFAULT_ROOT = Path(__file__).resolve().parent / "webcam_dataset"


def _overlay(frame: np.ndarray, lines: list[str], color=(80, 230, 255)) -> None:
    height = 36 + 34 * len(lines)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], height), (20, 20, 20), -1)
    for index, line in enumerate(lines):
        cv2.putText(frame, line, (16, 34 + 32 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.68, color, 2, cv2.LINE_AA)


def _save_sample(
    root: Path,
    split: str,
    participant: str,
    session: str,
    class_id: int,
    duration: float,
    width: int,
    height: int,
    world_frames: list[np.ndarray],
    image_frames: list[np.ndarray],
    visibility_frames: list[np.ndarray],
    detected_frames: list[bool],
    timestamps: list[float],
) -> str:
    detected = np.asarray(detected_frames, dtype=bool)
    sample_id = f"{participant}_{session}_A{class_id:02d}_{uuid4().hex[:8]}"
    sequence, elapsed = build_timed_pose_sequence(
        timestamps, world_frames, image_frames, visibility_frames,
        detected_frames, duration, width, height, sample_id,
    )
    raw_rel = Path("raw") / split / f"{sample_id}.npz"
    image_rel = Path("images") / split / f"A{class_id:02d}" / f"{sample_id}.png"
    raw_path, image_path = root / raw_rel, root / image_rel
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        raw_path,
        world=sequence.world,
        image=sequence.image,
        visibility=sequence.visibility,
        detected=sequence.detected,
        fps=np.float32(sequence.fps),
        timestamps_seconds=elapsed,
        requested_duration_seconds=np.float32(duration),
        frame_width=np.int32(width),
        frame_height=np.int32(height),
    )
    create_training_image(mediapipe_to_pku(sequence)).save(image_path)
    append_webcam_row(root, {
        "sample_id": sample_id,
        "path": image_rel.as_posix(),
        "raw_path": raw_rel.as_posix(),
        "class_id": class_id,
        "class_index": class_id - 1,
        "action": ACTION_NAMES[class_id - 1],
        "split": split,
        "participant": participant,
        "session": session,
        "frame_count": len(world_frames),
        "detected_frames": int(detected.sum()),
    })
    return sample_id


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect labeled MediaPipe webcam samples for domain adaptation"
    )
    parser.add_argument("--class-id", type=int, required=True, choices=range(1, 52))
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--participant", default="participant1")
    parser.add_argument("--session", default=time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_ASSET)
    args = parser.parse_args()
    if args.samples < 1 or args.duration <= 0:
        parser.error("--samples and --duration must be positive")

    model_path = mediapipe_safe_model_path(args.model)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    capture = cv2.VideoCapture(args.camera, backend)
    if not capture.isOpened() and backend != cv2.CAP_ANY:
        capture.release()
        capture = cv2.VideoCapture(args.camera, cv2.CAP_ANY)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}")

    action = ACTION_NAMES[args.class_id - 1]
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )
    saved = 0
    recording = False
    world_frames: list[np.ndarray] = []
    image_frames: list[np.ndarray] = []
    visibility_frames: list[np.ndarray] = []
    detected_frames: list[bool] = []
    timestamps: list[float] = []
    recording_started_at: float | None = None
    started_at = time.perf_counter()
    previous_timestamp = -1
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            while saved < args.samples:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Camera stopped returning frames")
                captured_at = time.perf_counter()
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp = max(previous_timestamp + 1,
                                int((time.perf_counter() - started_at) * 1000))
                previous_timestamp = timestamp
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp
                )
                found = bool(result.pose_world_landmarks and result.pose_landmarks)
                if recording:
                    if recording_started_at is None:
                        recording_started_at = captured_at
                    timestamps.append(captured_at)
                    detected_frames.append(found)
                    if found:
                        world, visibility = _landmark_array(result.pose_world_landmarks[0])
                        image, _ = _landmark_array(result.pose_landmarks[0])
                    else:
                        world = np.zeros((33, 3), np.float32)
                        image = np.zeros((33, 3), np.float32)
                        visibility = np.zeros(33, np.float32)
                    world_frames.append(world)
                    image_frames.append(image)
                    visibility_frames.append(visibility)
                    recorded_seconds = captured_at - recording_started_at
                    progress = min(recorded_seconds, args.duration)
                    _overlay(frame, [f"RECORDING {progress:.1f}/{args.duration:.1f}s", action],
                             (80, 100, 255))
                    if recorded_seconds >= args.duration:
                        detected_count = sum(detected_frames)
                        if len(world_frames) >= 15 and detected_count * 2 >= len(world_frames):
                            sample_id = _save_sample(
                                args.output.resolve(), args.split, args.participant,
                                args.session, args.class_id, args.duration, width, height,
                                world_frames, image_frames, visibility_frames,
                                detected_frames, timestamps,
                            )
                            saved += 1
                            print(f"Saved {saved}/{args.samples}: {sample_id}")
                        else:
                            print("Discarded sample: pose detected in fewer than half the frames")
                        recording = False
                        world_frames, image_frames = [], []
                        visibility_frames, detected_frames = [], []
                        timestamps = []
                        recording_started_at = None
                else:
                    _overlay(frame, [
                        f"A{args.class_id:02d}: {action}",
                        f"Saved {saved}/{args.samples} | SPACE record | ESC quit",
                        "Pose detected" if found else "Move fully into view",
                    ])
                cv2.imshow("Webcam adaptation sample collector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break
                if key == 32 and not recording:
                    recording = True
                    recording_started_at = None
    finally:
        capture.release()
        cv2.destroyAllWindows()
    print(f"Collection complete: {saved} sample(s) saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
