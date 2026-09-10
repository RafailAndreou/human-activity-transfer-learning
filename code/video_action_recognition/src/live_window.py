"""A movement window measured in elapsed time, not advertised camera FPS."""

from collections import deque

import numpy as np


class LivePoseWindow:
    def __init__(self, seconds=3.0, max_gap=0.5):
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("Window duration must be positive and finite")
        self.seconds = seconds
        self.max_gap = max_gap
        self.frames = deque()

    def clear(self):
        self.frames.clear()

    def append(self, timestamp, world, image, visibility):
        """Return True when a processing gap starts a new movement sequence."""
        reset = bool(self.frames and timestamp - self.frames[-1][0] > self.max_gap)
        if reset:
            self.clear()
        self.frames.append((timestamp, world, image, visibility))
        cutoff = timestamp - self.seconds
        # Keep one sample before the boundary for interpolation.
        while len(self.frames) > 2 and self.frames[1][0] <= cutoff:
            self.frames.popleft()
        return reset

    @property
    def duration(self):
        if len(self.frames) < 2:
            return 0.0
        return min(self.seconds, self.frames[-1][0] - self.frames[0][0])

    @property
    def ready(self):
        return len(self.frames) >= 15 and self.duration >= self.seconds

    def arrays(self):
        """Resample irregular observations onto a uniform time grid."""
        if not self.ready:
            raise ValueError("Collect a complete movement window first")
        times = np.asarray([frame[0] for frame in self.frames])
        grid = np.linspace(times[-1] - self.seconds, times[-1], len(times))
        outputs = []
        for field in (1, 2, 3):
            values = np.asarray([frame[field] for frame in self.frames])
            flat = values.reshape(len(times), -1)
            sampled = np.stack([np.interp(grid, times, column) for column in flat.T], axis=1)
            outputs.append(sampled.reshape(values.shape).astype(np.float32))
        return (*outputs, (len(grid) - 1) / self.seconds)
