# Video action recognition

This package converts a trimmed MP4 containing one action into MediaPipe
landmarks, maps its 33 landmarks to the PKU/Kinect 25-joint layout, creates the
same XYZ image used for training, predicts with `best.pt`, and can show video and
skeleton side-by-side.

This is a zero-shot cross-device experiment. Kinect and MediaPipe have different
coordinate/noise distributions, so prediction accuracy must be measured and will
likely require fine-tuning on labeled MediaPipe clips.

The baseline is now explicitly `xyz_imagenet_full_seed42/best.pt`, from the
documented full-fine-tuning experiment (seed 42 fixed for the demo, not selected
as the best seed). It does not silently fall back to the older root `best.pt`.
An existing `webcam_best.pt` still takes precedence. The selected checkpoint is
printed at startup; `--checkpoint` overrides it. A recorded normalization hash
must match the local normalization file. Legacy/adapted checkpoints without
that record emit an unverified-compatibility warning. Matching these checks
does not establish Kinect-to-MediaPipe coordinate equivalence or webcam accuracy.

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
Windows interface or start live prediction from the default camera:

```powershell
python .\code\video_action_recognition\run_complete_demo.py
```

Choose **Select video file** or **Use live camera** in the startup window. Live
mode uses a three-second movement window measured using frame-read timestamps,
resamples observations uniformly in time, and updates predictions at most twice
per second. It requires a complete window with at least 15 observations.
Processing gaps longer than half a second restart collection to avoid bridging
missing motion. These timestamps measure frame reads, not sensor exposure time;
camera buffering can still add latency.
It waits for three prediction updates and requires at least 60% agreement.
Losing the pose clears the window and old prediction immediately. Press Escape
to close it. Displayed scores are heuristic model scores, not calibrated
probabilities or a reliable detector of activities outside the trained classes.

To start the camera directly (camera index 0 by default):

```powershell
python .\code\video_action_recognition\run_complete_demo.py --camera
```

For a secondary camera, provide its index, for example `--camera 1`.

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

Current scope: one person, one trimmed action per video, plus an experimental
rolling-window live demo. Validated continuous action segmentation, two-person
MediaPipe tracking, and object-aware recognition are future work.

## Improve webcam predictions with domain adaptation

The original checkpoint is trained on Kinect/PKU skeletons. Collect labeled
MediaPipe samples from the webcam so the model can adapt to the different camera,
landmark, and noise distribution. Use different recording sessions for training
and validation; do not copy samples between splits.

Collect approximately 20-40 training clips and 5-10 validation clips for every
action that matters to the live demo. Press Space to record each three-second
clip and Escape to stop:

```powershell
python .\code\video_action_recognition\05_collect_webcam_samples.py `
  --class-id 1 --samples 30 --split train --participant rafail --session day1

python .\code\video_action_recognition\05_collect_webcam_samples.py `
  --class-id 1 --samples 10 --split validation --participant rafail --session day2
```

Repeat with the appropriate class ID for each action, then fine-tune from the PKU
checkpoint. By default, 1,000 PKU images are mixed into training to reduce
catastrophic forgetting:

Clip duration is measured from frame-read timestamps instead of the camera's
advertised FPS. Each accepted recording contains at least 15 frames and pose
detections in at least half of its captured frames. Saved landmarks are
resampled uniformly across the final requested duration; the raw NPZ also stores
the elapsed timestamps used for that representation.

```powershell
python .\code\video_action_recognition\06_finetune_webcam.py
```

The best validation checkpoint is written to
`code/training/checkpoints/webcam_best.pt`. Once it exists, the prediction tools
and live demo select it automatically. Keep a separately recorded `test` split
for final reporting; do not use test clips to choose epochs or settings.

After all choices are frozen, evaluate once on webcam clips captured in a third,
untouched session:

```powershell
python .\code\video_action_recognition\07_evaluate_webcam.py
```

This writes top-1/top-5 metrics, per-class results, and a confusion matrix beside
the adapted checkpoint as `webcam_best.test_metrics.json`.
