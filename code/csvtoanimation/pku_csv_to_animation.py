"""Visualize PKU-MMD skeleton CSV files as a Matplotlib animation.

Each CSV row is treated as one frame.  A row contains 150 values:
2 people * 25 Kinect joints * 3 coordinates (x, y, z).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.widgets import Button


# Kinect v2 / PKU-MMD joint connections (converted from 1-based to 0-based).
BONES = [
    (0, 1), (1, 20), (20, 2), (2, 3),
    (20, 4), (4, 5), (5, 6), (6, 7),
    (20, 8), (8, 9), (9, 10), (10, 11),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19),
]

DEFAULT_DATA = (
    Path(__file__).resolve().parents[1]
    / "vernikos" / "Dataset" / "Dataset" / "actionsCsvPKU" / "actionsL"
)


def find_csvs(path: Path) -> list[Path]:
    """Return a CSV or all CSV files in a folder, sorted by filename."""
    if path.is_file():
        if path.suffix.lower() != ".csv":
            raise ValueError(f"Expected a .csv file, got: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)

    files = sorted(path.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {path}")
    return files


def load_skeletons(csv_path: Path) -> np.ndarray:
    """Load data with shape (frames, people, joints, xyz)."""
    data = np.loadtxt(csv_path, delimiter=",", dtype=float, ndmin=2)
    expected_columns = 2 * 25 * 3
    # Some converted single-person NTU files contain only 74 placeholder zeros
    # for person 2. The missing value is necessarily another zero.
    if data.shape[1] == expected_columns - 1:
        data = np.pad(data, ((0, 0), (0, 1)), constant_values=0.0)
    if data.shape[1] != expected_columns:
        raise ValueError(
            f"Expected {expected_columns} columns, but {csv_path.name} has "
            f"{data.shape[1]}"
        )
    return data.reshape(len(data), 2, 25, 3)


def equal_limits(points: np.ndarray) -> tuple[tuple[float, float], ...]:
    """Compute fixed, equally scaled XYZ limits while ignoring absent people."""
    valid = points[np.any(points != 0.0, axis=-1)]
    if not len(valid):
        raise ValueError("The CSV contains no non-zero skeleton coordinates")
    low = valid.min(axis=0)
    high = valid.max(axis=0)
    center = (low + high) / 2
    radius = max(float((high - low).max()) / 2, 0.1) * 1.08
    return tuple((float(c - radius), float(c + radius)) for c in center)


def plot_coordinates(points: np.ndarray) -> np.ndarray:
    """Make PKU Y (body height) the vertical Matplotlib Z plotting axis."""
    return points[..., [0, 2, 1]]


def build_animation(
    csv_files: list[Path], start_index: int, fps: float, navigable: bool = True
) -> tuple[plt.Figure, FuncAnimation]:
    state = {
        "file_index": start_index,
        "frame": 0,
        "skeletons": plot_coordinates(load_skeletons(csv_files[start_index])),
        "paused": False,
        "fps": fps,
        "last_tick": time.perf_counter(),
        "frame_progress": 0.0,
        "show_numbers": True,
    }
    fig = plt.figure(figsize=(8, 7))
    fig.subplots_adjust(bottom=0.12)
    ax = fig.add_subplot(111, projection="3d")
    colors = ("tab:blue", "tab:orange")
    lines = [
        [ax.plot([], [], [], "-o", color=color, markersize=3, linewidth=2)[0]
         for _ in BONES]
        for color in colors
    ]
    joint_labels = [
        [ax.text(0, 0, 0, str(joint), color=color, fontsize=8)
         for joint in range(25)]
        for color in colors
    ]

    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=12, azim=-90)
    frame_text = ax.text2D(0.02, 0.96, "", transform=ax.transAxes)
    help_text = ax.text2D(
        0.5, 0.01,
        "Wheel / Left-Right: CSV    Space: pause    +/-: speed    N: numbers",
        ha="center", transform=ax.transAxes,
    )

    def apply_file(file_index: int) -> None:
        state["file_index"] = file_index % len(csv_files)
        path = csv_files[state["file_index"]]
        state["skeletons"] = plot_coordinates(load_skeletons(path))
        state["frame"] = 0
        state["frame_progress"] = 0.0
        state["last_tick"] = time.perf_counter()
        xlim, depth_lim, height_lim = equal_limits(state["skeletons"])
        ax.set(
            xlim=xlim,
            ylim=depth_lim,
            zlim=height_lim,
            xlabel="X",
            ylabel="Z (depth)",
            zlabel="Y (height)",
        )
        fig.suptitle(
            f"{path.name}  [{state['file_index'] + 1}/{len(csv_files)}]"
        )
        print(f"Loaded {len(state['skeletons'])} frames from {path}")

    apply_file(start_index)

    def update(_frame_number: int):
        skeletons = state["skeletons"]
        frame_number = state["frame"] % len(skeletons)
        artists = []
        for person_number, person in enumerate(skeletons[frame_number]):
            present = np.any(person != 0.0)
            for line, (start, end) in zip(lines[person_number], BONES):
                if present and np.any(person[[start, end]] != 0.0):
                    segment = person[[start, end]]
                    line.set_data_3d(segment[:, 0], segment[:, 1], segment[:, 2])
                else:
                    line.set_data_3d([], [], [])
                artists.append(line)
            for joint_number, label in enumerate(joint_labels[person_number]):
                joint_present = present and np.any(person[joint_number] != 0.0)
                label.set_visible(state["show_numbers"] and joint_present)
                if joint_present:
                    label.set_position_3d(tuple(person[joint_number]))
                artists.append(label)
        frame_text.set_text(
            f"Frame {frame_number + 1}/{len(skeletons)}  |  {state['fps']:g} FPS"
        )
        now = time.perf_counter()
        if navigable and not state["paused"]:
            state["frame_progress"] += (
                now - state["last_tick"]
            ) * state["fps"]
            frames_to_advance = int(state["frame_progress"])
            if frames_to_advance:
                state["frame"] = (
                    frame_number + frames_to_advance
                ) % len(skeletons)
                state["frame_progress"] -= frames_to_advance
        elif not navigable and not state["paused"]:
            state["frame"] = (frame_number + 1) % len(skeletons)
        state["last_tick"] = now
        artists.extend((frame_text, help_text))
        return artists

    def change_file(step: int) -> None:
        if len(csv_files) > 1:
            apply_file(state["file_index"] + step)
            fig.canvas.draw_idle()

    def on_scroll(event) -> None:
        change_file(1 if event.button == "down" else -1)

    def on_key(event) -> None:
        if event.key in ("right", "down", "pagedown"):
            change_file(1)
        elif event.key in ("left", "up", "pageup"):
            change_file(-1)
        elif event.key == " ":
            state["paused"] = not state["paused"]
            state["last_tick"] = time.perf_counter()
        elif event.key in ("+", "="):
            state["fps"] = min(state["fps"] + 5, 240)
        elif event.key in ("-", "_"):
            state["fps"] = max(state["fps"] - 5, 1)
        elif event.key in ("n", "N"):
            state["show_numbers"] = not state["show_numbers"]

    # Keep Button objects alive by attaching them to the figure.
    if navigable:
        previous_ax = fig.add_axes((0.35, 0.025, 0.12, 0.05))
        next_ax = fig.add_axes((0.53, 0.025, 0.12, 0.05))
        fig.navigation_buttons = (Button(previous_ax, "Previous CSV"),
                                  Button(next_ax, "Next CSV"))
        fig.navigation_buttons[0].on_clicked(lambda _event: change_file(-1))
        fig.navigation_buttons[1].on_clicked(lambda _event: change_file(1))
        fig.canvas.mpl_connect("scroll_event", on_scroll)
        fig.canvas.mpl_connect("key_press_event", on_key)

    animation = FuncAnimation(
        fig,
        update,
        frames=None if navigable else len(state["skeletons"]),
        # The interactive timeline uses elapsed time, not redraw frequency.
        interval=15 if navigable else 1000 / fps,
        blit=False,
        repeat=not navigable,
        cache_frame_data=False,
    )
    return fig, animation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animate a PKU-MMD skeleton CSV (one row per frame)."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_DATA,
        help="CSV file or a folder containing CSVs (default: actionsL)",
    )
    parser.add_argument(
        "--index", type=int, default=0,
        help="CSV index to use when input is a folder, after sorting by name",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Playback/export FPS")
    parser.add_argument(
        "--output", type=Path,
        help="Save to .gif or .mp4 instead of opening an interactive window",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be greater than zero")

    csv_files = find_csvs(args.input.expanduser().resolve())
    if not -len(csv_files) <= args.index < len(csv_files):
        raise IndexError(
            f"--index {args.index} is invalid; folder contains {len(csv_files)} CSVs"
        )
    start_index = args.index % len(csv_files)
    fig, animation = build_animation(
        csv_files, start_index, args.fps, navigable=args.output is None
    )

    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() == ".gif":
            animation.save(output, writer=PillowWriter(fps=args.fps))
        elif output.suffix.lower() == ".mp4":
            animation.save(output, writer="ffmpeg", fps=args.fps)
        else:
            raise ValueError("--output must end in .gif or .mp4")
        plt.close(fig)
        print(f"Saved animation to {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
