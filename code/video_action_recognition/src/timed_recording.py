"""Create a uniformly sampled pose sequence from timestamped camera frames."""

import numpy as np

from .extraction import PoseSequence, _interpolate_missing


def _resample(values: np.ndarray, timestamps: np.ndarray,
              target_times: np.ndarray) -> np.ndarray:
    flat = values.reshape(len(values), -1)
    sampled = np.stack([
        np.interp(target_times, timestamps, column) for column in flat.T
    ], axis=1)
    return sampled.reshape((len(target_times), *values.shape[1:])).astype(np.float32)


def build_timed_pose_sequence(
    timestamps,
    world_frames,
    image_frames,
    visibility_frames,
    detected_frames,
    duration: float,
    width: int,
    height: int,
    source: str,
) -> tuple[PoseSequence, np.ndarray]:
    """Resample the final requested duration using actual frame-read times."""
    times = np.asarray(timestamps, dtype=np.float64)
    detected = np.asarray(detected_frames, dtype=bool)
    world = np.asarray(world_frames, dtype=np.float32)
    image = np.asarray(image_frames, dtype=np.float32)
    visibility = np.asarray(visibility_frames, dtype=np.float32)
    lengths = {len(times), len(world), len(image), len(visibility), len(detected)}
    if len(lengths) != 1 or not len(times):
        raise ValueError("Timestamp and pose arrays must have the same non-zero length")
    if duration <= 0 or not np.isfinite(duration):
        raise ValueError("Duration must be positive and finite")
    if len(times) < 15 or times[-1] - times[0] < duration:
        raise ValueError("Recording is shorter than the requested duration")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be finite and strictly increasing")
    if not detected.any():
        raise ValueError("No pose was detected")

    start = times[-1] - duration
    first = max(0, int(np.searchsorted(times, start)) - 1)
    times = times[first:]
    detected = detected[first:]
    world = _interpolate_missing(world[first:], detected)
    image = _interpolate_missing(image[first:], detected)
    visibility = visibility[first:]

    sample_count = max(15, len(times))
    target_times = np.linspace(start, times[-1], sample_count)
    sampled_detected = _resample(
        detected.astype(np.float32)[:, None], times, target_times
    )[:, 0] >= 0.5
    sequence = PoseSequence(
        world=_resample(world, times, target_times),
        image=_resample(image, times, target_times),
        visibility=_resample(visibility, times, target_times),
        detected=sampled_detected,
        fps=(sample_count - 1) / duration,
        frame_width=width,
        frame_height=height,
        source=source,
    )
    return sequence, target_times - target_times[0]
