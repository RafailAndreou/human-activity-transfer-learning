from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from .constants import ACTION_NAMES
from .paths import DEFAULT_CHECKPOINT, PROJECT_ROOT

CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from training.src.dataset import image_transform
from training.src.model import create_model


@dataclass(frozen=True)
class ActionPrediction:
    class_id: int
    name: str
    confidence: float


class ActionPredictor:
    """Reusable ResNet action predictor loaded once for repeated inference."""

    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT,
                 device: str | None = None):
        self.checkpoint = Path(checkpoint).resolve()
        if not self.checkpoint.is_file():
            raise FileNotFoundError(self.checkpoint)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = create_model(pretrained=False).to(self.device)
        state = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.transform = image_transform(224)

    def predict(self, image: Image.Image, top_k: int = 5) -> list[ActionPrediction]:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
        values, indexes = probabilities.topk(min(top_k, len(ACTION_NAMES)))
        return [
            ActionPrediction(index + 1, ACTION_NAMES[index], float(value))
            for index, value in zip(indexes.tolist(), values.tolist())
        ]
