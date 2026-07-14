from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .manifest import read_manifest


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_transform(size: int = 224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class SkeletonImageDataset(Dataset):
    def __init__(self, manifest_path: str | Path, generated_root: str | Path,
                 split: str, size: int = 224):
        self.rows = read_manifest(manifest_path)
        self.generated_root = Path(generated_root)
        self.split = split
        self.transform = image_transform(size)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.generated_root / self.split / row["camera"] / f"{row['sample_id']}.png"
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["class_index"]), row["sample_id"], row["camera"]

