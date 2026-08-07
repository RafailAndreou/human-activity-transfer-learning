# Video action recognition

This package converts a trimmed MP4 containing one action into MediaPipe
landmarks, maps its 33 landmarks to the PKU/Kinect 25-joint layout, creates the
same XYZ image used for training, predicts with `best.pt`, and can show video and
skeleton side-by-side.

This is a zero-shot cross-device experiment. Kinect and MediaPipe have different
coordinate/noise distributions, so prediction accuracy must be measured and will
likely require fine-tuning on labeled MediaPipe clips.

## Commands

From the repository root with `.venv` activated:

```powershell
python -m pip install -r .\code\video_action_recognition\requirements.txt
```

The official full Pose Landmarker asset is already present locally. If it must be
restored later, download it from:

```text
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

and save it as:

```text
code/video_action_recognition/assets/pose_landmarker_full.task
```

The library transparently copies this asset to an ASCII-only temporary path when
running on Windows because MediaPipe cannot open native model assets through the
Greek characters in the project path.

## Individual stages

Run the complete demo without a video argument to select a file using the native
Windows file picker:

```powershell
python .\code\video_action_recognition\run_complete_demo.py
```

You can still provide a path directly when using the program from a script or
terminal:

```powershell
python .\code\video_action_recognition\01_mp4_to_mediapipe.py action.mp4
python .\code\video_action_recognition\02_visualize_skeleton.py action.pose.npz
python .\code\video_action_recognition\03_create_model_image.py action.pose.npz
python .\code\video_action_recognition\04_predict_action.py action.mp4
python .\code\video_action_recognition\run_complete_demo.py action.mp4
```

Press Escape to close the complete demo. Save it without opening a window:

```powershell
python .\code\video_action_recognition\run_complete_demo.py action.mp4 `
  --output .\code\video_action_recognition\outputs\result.mp4 --no-window
```

Stage 04 also accepts `.pose.npz` and model PNG inputs.

## Library

```python
import sys
sys.path.insert(0, "code")
from video_action_recognition import (
    extract_video, mediapipe_to_pku, create_training_image, ActionPredictor,
)

pose = extract_video("action.mp4")
pku = mediapipe_to_pku(pose)
image = create_training_image(pku)
prediction = ActionPredictor().predict(image)[0]
```

Current scope: one person, one trimmed action per video. Continuous recognition,
two-person MediaPipe tracking, and object-aware recognition are future work.
