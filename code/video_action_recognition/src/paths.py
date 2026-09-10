from pathlib import Path
import shutil
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TRAINING_ROOT = PROJECT_ROOT / "code" / "training"
DEFAULT_MODEL_ASSET = PACKAGE_ROOT / "assets" / "pose_landmarker_full.task"
BASE_CHECKPOINT = TRAINING_ROOT / "checkpoints" / "xyz_imagenet_full_seed42" / "best.pt"
ADAPTED_CHECKPOINT = TRAINING_ROOT / "checkpoints" / "webcam_best.pt"
DEFAULT_CHECKPOINT = ADAPTED_CHECKPOINT if ADAPTED_CHECKPOINT.is_file() else BASE_CHECKPOINT
DEFAULT_NORMALIZATION = TRAINING_ROOT / "manifests" / "normalization.json"


def mediapipe_safe_model_path(path: str | Path = DEFAULT_MODEL_ASSET) -> Path:
    """Copy model to an ASCII temp path when MediaPipe cannot handle Unicode."""
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        str(source).encode("ascii")
        return source
    except UnicodeEncodeError:
        target = Path(tempfile.gettempdir()) / "pose_landmarker_full.task"
        if not target.exists() or target.stat().st_size != source.stat().st_size:
            shutil.copy2(source, target)
        return target
