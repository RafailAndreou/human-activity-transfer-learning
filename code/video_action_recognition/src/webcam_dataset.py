from __future__ import annotations

import csv
import sys
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.src.dataset import image_transform


FIELDS = (
    "sample_id",
    "path",
    "raw_path",
    "class_id",
    "class_index",
    "action",
    "split",
    "participant",
    "session",
    "frame_count",
    "detected_frames",
)


def read_webcam_rows(root: str | Path, split: str | None = None) -> list[dict[str, str]]:
    root = Path(root)
    manifest = root / "metadata.csv"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Webcam manifest not found: {manifest}. Collect samples first."
        )
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return rows


def append_webcam_row(root: str | Path, row: dict) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "metadata.csv"
    exists = manifest.exists()
    with manifest.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


class WebcamImageDataset(Dataset):
    def __init__(self, root: str | Path, split: str, size: int = 224):
        self.root = Path(root).resolve()
        self.rows = read_webcam_rows(self.root, split)
        self.transform = image_transform(size)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.root / row["path"]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["class_index"]), row["sample_id"], "webcam"
