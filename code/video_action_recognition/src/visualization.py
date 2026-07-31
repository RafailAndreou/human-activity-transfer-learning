from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from .constants import PKU_CONNECTIONS


class SkeletonRenderer:
    """Stable front-view renderer used by the side-by-side OpenCV demo."""

    def __init__(self, coordinates: np.ndarray, width: int = 640, height: int = 480):
        self.coordinates = np.asarray(coordinates)
        self.width, self.height = width, height
        person = self.coordinates[:, 0]
        valid = person[np.any(person != 0, axis=-1)]
        if not len(valid):
            raise ValueError("Skeleton sequence has no visible joints")
        low, high = valid[:, :2].min(axis=0), valid[:, :2].max(axis=0)
        center = (low + high) / 2
        radius = max(float((high - low).max()) / 2, 0.1) * 1.15
        self.low, self.high = center - radius, center + radius

    def _point(self, joint: np.ndarray) -> tuple[int, int]:
        x = int((joint[0] - self.low[0]) / (self.high[0] - self.low[0]) * self.width)
        y = int((self.high[1] - joint[1]) / (self.high[1] - self.low[1]) * self.height)
        return x, y

    def render(self, frame_number: int, numbers: bool = False) -> np.ndarray:
        canvas = np.full((self.height, self.width, 3), 24, dtype=np.uint8)
        body = self.coordinates[min(frame_number, len(self.coordinates) - 1), 0]
        for start, end in PKU_CONNECTIONS:
            if np.any(body[start] != 0) and np.any(body[end] != 0):
                cv2.line(canvas, self._point(body[start]), self._point(body[end]),
                         (80, 220, 255), 3, cv2.LINE_AA)
        for number, joint in enumerate(body):
            if np.any(joint != 0):
                point = self._point(joint)
                cv2.circle(canvas, point, 5, (30, 120, 255), -1, cv2.LINE_AA)
                if numbers:
                    cv2.putText(canvas, str(number), (point[0] + 5, point[1] - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1,
                                cv2.LINE_AA)
        return canvas


def animate_skeleton(coordinates: np.ndarray, fps: float = 30.0,
                     show_numbers: bool = True) -> tuple[plt.Figure, FuncAnimation]:
    """Show the mapped PKU skeleton as the earlier Matplotlib 3D animation."""
    coordinates = np.asarray(coordinates)
    valid = coordinates[np.any(coordinates != 0, axis=-1)]
    low, high = valid.min(axis=0), valid.max(axis=0)
    center, radius = (low + high) / 2, max((high - low).max() / 2, 0.1) * 1.1
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(111, projection="3d")
    ax.set(xlim=(center[0]-radius, center[0]+radius),
           ylim=(center[2]-radius, center[2]+radius),
           zlim=(center[1]-radius, center[1]+radius),
           xlabel="X", ylabel="Z (depth)", zlabel="Y (height)")
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=12, azim=-90)
    lines = [ax.plot([], [], [], "-o", linewidth=2, markersize=3)[0]
             for _ in PKU_CONNECTIONS]
    labels = [ax.text(0, 0, 0, str(j), fontsize=8) for j in range(25)]
    status = ax.text2D(0.02, 0.96, "", transform=ax.transAxes)

    def update(frame):
        body = coordinates[frame, 0]; artists = []
        for line, (start, end) in zip(lines, PKU_CONNECTIONS):
            segment = body[[start, end]]
            line.set_data_3d(segment[:, 0], segment[:, 2], segment[:, 1]); artists.append(line)
        for joint, label in enumerate(labels):
            label.set_visible(show_numbers)
            label.set_position_3d((body[joint, 0], body[joint, 2], body[joint, 1]))
            artists.append(label)
        status.set_text(f"Frame {frame + 1}/{len(coordinates)}"); artists.append(status)
        return artists

    animation = FuncAnimation(fig, update, frames=len(coordinates),
                              interval=1000 / fps, repeat=True, blit=False)
    return fig, animation

