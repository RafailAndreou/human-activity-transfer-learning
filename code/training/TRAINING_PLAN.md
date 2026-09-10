# PKU Skeleton Action Recognition: Transfer-Learning Plan

## 1. Goal and chosen approach

Train a 51-class PKU-MMD action classifier by fine-tuning an ImageNet-pretrained
ResNet-18. The authoritative input remains the skeleton CSV data. Each sequence
will be converted reproducibly into a three-channel skeleton image:

- image width: time, resampled to 224 frames;
- image height: 50 rows (25 joints for each of two people);
- red, green, blue channels: normalized X, Y, Z coordinates;
- final network input: 224 x 224 x 3.

This representation retains joint coordinates and temporal order, maps naturally
to an ImageNet model, and is easier to explain and reproduce than relying on the
provided DST/DFT/FFT images. Those images will be treated only as possible later
ablation experiments, not as training inputs for the first model.

The dataset currently contains approximately 21,455 CSV clips (7,151/7,152 per
camera), 51 classes, and 357 original recording IDs.

## 2. Leakage-safe experimental protocol

The filename prefix before the first underscore identifies the original PKU
recording. All action clips and all L/M/R camera views from one original recording
must be assigned to the same partition.

Target proportions are 70% training, 15% validation, and 15% final test, using a
fixed random seed. The split script should optimize class balance while treating
the recording ID as an indivisible group. Random per-image or per-clip splitting
is forbidden because it would put near-duplicate camera views or adjacent action
segments in different partitions.

The test manifest is generated once and remains untouched until model selection
is complete. Validation chooses hyperparameters and checkpoints. Report both
clip-level results and results separated by L/M/R camera.

## 3. Planned folder layout

All new source files, generated representations, manifests, checkpoints, and
reports live below this `training` folder. The original dataset remains in its
existing location and is read-only input.

```text
training/
  TRAINING_PLAN.md
  README.md
  requirements.txt
  config.yaml
  scripts/
    00_audit_dataset.py
    01_build_manifest.py
    02_split_manifest.py
    03_generate_skeleton_images.py
    04_verify_generated_data.py
    05_train.py
    06_evaluate.py
    07_predict.py
    08_export_model.py
  src/
    __init__.py
    config.py
    naming.py
    skeleton_io.py
    transforms.py
    dataset.py
    model.py
    metrics.py
    reproducibility.py
  manifests/
    all.csv
    train.csv
    validation.csv
    test.csv
  generated/
    skeleton_images/
  checkpoints/
  reports/
    figures/
    predictions/
  exported/
  tests/
```

Generated/output directories should be ignored by Git except for placeholder
files. Scripts must use paths from `config.yaml`; paths must not be duplicated as
hard-coded strings.

## 4. One script per pipeline step

### Step 0 — `scripts/00_audit_dataset.py`

Inspect the raw PKU folders before any processing.

- Confirm the expected L/M/R directory structure.
- Validate every CSV is numeric and each row has 150 values.
- Interpret rows as `(frames, 2 people, 25 joints, 3 coordinates)`.
- Check labels parsed from filenames against `labelsL/M/R.csv`.
- Count clips, frames, recording groups, cameras, classes, missing people, NaNs,
  infinities, and all-zero sequences.
- Check whether corresponding L/M/R filenames exist.
- Write `reports/audit.json` and CSV lists of invalid or missing samples.
- Exit nonzero for errors that would make later processing unsafe.

Acceptance criterion: every sample used downstream is accounted for and valid,
or is explicitly excluded with a recorded reason.

### Step 1 — `scripts/01_build_manifest.py`

Create `manifests/all.csv`, one row per CSV clip, with at least:

```text
sample_id, path, filename, recording_id, segment_id, camera, class_id,
class_index, frame_count, people_count
```

`class_id` retains the PKU label (1-51); `class_index` is zero-based for PyTorch.
Use paths relative to the project/dataset roots where practical. Fail on duplicate
`sample_id` values or disagreement between filename and label files.

Acceptance criterion: manifest counts equal the validated audit counts.

### Step 2 — `scripts/02_split_manifest.py`

Produce `train.csv`, `validation.csv`, and `test.csv`.

- Group exclusively by `recording_id`, across all cameras and segments.
- Approximate 70/15/15 while balancing the 51-class distributions.
- Use a deterministic seed from `config.yaml`.
- Assert that group intersections between splits are empty.
- Write split sizes, class counts, and camera counts to
  `reports/split_summary.json` and distribution plots to `reports/figures/`.

Acceptance criterion: zero recording leakage, all 51 classes represented in each
split when the group constraints permit it, and reruns produce identical files.

### Step 3 — `scripts/03_generate_skeleton_images.py`

Convert the CSV sequences to the selected transfer-learning representation.

For every frame/person:

1. mark an all-zero person as absent;
2. translate each present person relative to its spine-base joint (joint 0);
3. scale by a stable body-size measurement, with an epsilon guard;
4. preserve a second person's relative displacement so interaction geometry is
   not lost (the exact rule must be documented and tested);
5. linearly resample time to 224 positions without changing the original CSV;
6. arrange 50 joint rows by 224 time columns;
7. map the three representation channels to RGB using fixed clipping bounds
   learned from **training data only**, saved separately for XYZ, motion and FFT;
8. resize height to 224 with bilinear interpolation and save an RGB PNG.

The output path should preserve split/camera identity and use a collision-free
sample ID. The script must be restartable: skip a valid existing output unless
`--overwrite` is provided. Support a small `--limit` for quick tests.

Do not compute statistics from validation or test data. Do not apply ImageNet mean
and standard deviation while creating PNGs; that belongs in the model data loader.

Acceptance criterion: exactly one valid 224x224 RGB image for every manifest row,
with no use of validation/test data in fitted normalization values.

The controlled alternatives are generated by the same script. `motion` is the
frame-to-frame difference after temporal resampling and ignores transitions to
or from missing joints. `fft` is `log(1 + magnitude)` of the real FFT along the
time axis. Its 113 non-negative frequency bins for a 224-step sequence are
resized to the common network input width. FFT magnitude discards phase and
absolute temporal alignment; this limitation must be stated with its results.

### Step 4 — `scripts/04_verify_generated_data.py`

Validate the generated representation before expensive training.

- Check output counts, dimensions, modes, readable files, and manifest mapping.
- Detect constant/blank images and extreme clipping rates.
- Create class-balanced contact sheets under `reports/figures/`.
- Numerically test a few normalization/resampling cases.

Acceptance criterion: no missing/corrupt images and visual inspection shows that
different actions and motion over time remain distinguishable.

### Step 5 — `scripts/05_train.py`

Fine-tune an ImageNet-pretrained ResNet-18 using PyTorch/torchvision.

Initial training schedule:

1. replace the final layer with a 51-class head;
2. freeze the backbone and train the head for about 5 epochs;
3. unfreeze the final ResNet block and head for about 15-25 more epochs with a
   lower backbone learning rate;
4. optionally unfreeze the entire network only if validation results justify it.

Use cross-entropy initially. If the audit shows harmful imbalance, use weighted
sampling or class-weighted loss, but not both without an explicit experiment.
Use ImageNet normalization. Safe initial augmentation is small temporal
crop/translation implemented before or during image creation; do not use ordinary
horizontal image flipping unless it also swaps left/right joints correctly.

Track training loss, validation loss, top-1 accuracy, macro F1, balanced accuracy,
learning rate, and per-camera validation accuracy. Save:

- `checkpoints/best.pt` selected by validation macro F1;
- `checkpoints/last.pt` for resuming;
- configuration, seed, class mapping, optimizer, scheduler, and epoch state;
- TensorBoard/CSV history under `reports/`.

Use early stopping and deterministic seeds. Provide `--resume`, `--device`, and a
small smoke-test mode. The test manifest must not be loaded by this script.

Acceptance criterion: a CPU smoke test completes one batch forward/backward, then
a full run produces reproducible checkpoints and improving validation metrics.

### Step 6 — `scripts/06_evaluate.py`

Load `best.pt` once model selection is final and evaluate the locked test set.

- Report top-1 and top-5 accuracy, macro/weighted F1, balanced accuracy, and
  per-class precision/recall/F1.
- Produce a normalized confusion matrix.
- Report metrics separately for L, M, and R cameras.
- Optionally average logits across the three camera views of the same clip and
  clearly label this as a separate multi-view result.
- Save every prediction with sample ID, truth, predicted class, and confidence.
- Write machine-readable JSON/CSV plus figures under `reports/`.

Acceptance criterion: evaluation is deterministic, traceable to one checkpoint,
and contains no tuning based on test outcomes.

### Step 7 — `scripts/07_predict.py`

Provide inference for one raw PKU CSV or one generated image. Reuse exactly the
saved training normalization and class mapping. Print top-k predicted actions and
probabilities; optionally save the generated skeleton image for debugging.

Acceptance criterion: the same sample produces the same preprocessing and logits
as it does in `06_evaluate.py`.

### Step 8 — `scripts/08_export_model.py`

Export the final network to TorchScript and optionally ONNX, together with class
names, normalization, expected input dimensions, and a model card containing the
split protocol and metrics. Verify exported-model logits against PyTorch on a
fixed example within a small tolerance.

Acceptance criterion: the exported artifact runs independently on a sample and
matches the original model.

## 5. Supporting modules and tests

Logic shared by scripts belongs in `src/`, not copied between scripts. Tests
should cover filename parsing, joint/person reshaping, missing-person handling,
temporal interpolation, normalization, group-disjoint splitting, and dataset/model
tensor shapes. A tiny synthetic fixture belongs under `tests/`; no real dataset
copies should be committed there.

## 6. Configuration and reproducibility

`config.yaml` should hold dataset roots, output roots, seed, split proportions,
image size, clipping policy, batch size, workers, learning rates, epochs, and
early-stopping patience. Each script records the effective configuration and Git
commit when possible. `requirements.txt` pins compatible versions of PyTorch,
torchvision, NumPy, pandas, scikit-learn, Pillow, matplotlib, PyYAML, and
TensorBoard after checking the available CPU/GPU and Python version.

## 7. Experiment order

Run experiments in this order, changing one major choice at a time:

1. ResNet-18 ImageNet weights with XYZ skeleton images (baseline).
2. Frozen-backbone versus partial/full fine-tuning.
3. Class weighting if macro F1 exposes minority-class failure.
4. Normalized velocity or position-plus-motion image representation.
5. DST/DFT/FFT representations only as controlled ablations generated by our own
   documented script from the same leakage-safe manifests.
6. A skeleton-native model such as ST-GCN as a non-transfer-learning comparison,
   if time and thesis scope allow.

Any future DST/DFT/FFT experiment gets its own generation script and output
subfolder, uses the exact same manifests, fits parameters on training only, and is
evaluated with the same metrics. This makes comparisons scientifically meaningful.

## 8. Recommended execution sequence

```text
00_audit_dataset.py
  -> 01_build_manifest.py
  -> 02_split_manifest.py
  -> 03_generate_skeleton_images.py
  -> 04_verify_generated_data.py
  -> 05_train.py
  -> 06_evaluate.py
  -> 07_predict.py
  -> 08_export_model.py
```

Implementation should proceed one script at a time, with its acceptance criterion
passing before the next script is started.
