# Final evaluation implementation / safety runbook

This implements, and does not amend, `FINAL_EVALUATION_PROTOCOL.md` at commit
`82b4cbf6d60351a4e15cf5f7f6b3395a33aa586d`. Test inference has not been run.

## Preflight only

From the repository root, use the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -u code/training/scripts/06_evaluate.py --run xyz_imagenet_full_seed42 --dry-run
.\.venv\Scripts\python.exe -u code/training/scripts/06_evaluate.py --run xyz_scratch_seed42 --dry-run
.\.venv\Scripts\python.exe -u code/training/scripts/06_evaluate.py --run motion_imagenet_full_seed42 --dry-run
.\.venv\Scripts\python.exe -u code/training/scripts/06_evaluate.py --run fft_imagenet_full_seed42 --dry-run
```

Omitting both mode flags also means dry run. This does not open or hash test.csv,
enumerate test images, construct a dataset, run inference, or create output folders.
It reads the immutable protocol from Git and checks the working protocol matches;
checks configuration, train/validation manifests, normalization files and exact
checkpoint SHA-256; loads the verified checkpoint on CPU and verifies epoch,
classes, representation, seed, initialization, strategy, finite weights and
agreement with external provenance. Dataset/model/transform/reproducibility
sources must still match the frozen commit. No alternate checkpoint/config,
representation, device or metric options are accepted.

## Commands for later authorized execution — NOT run during preparation

Run sequentially in a visible terminal. Stop on any failure; do not launch all
four concurrently or proceed to another run after an unexplained error.

```powershell
.\.venv\Scripts\python.exe -u code/training/scripts/06_evaluate.py --run xyz_imagenet_full_seed42 --execute
.\.venv\Scripts\python.exe -u code/training/scripts/06_evaluate.py --run xyz_scratch_seed42 --execute
.\.venv\Scripts\python.exe -u code/training/scripts/06_evaluate.py --run motion_imagenet_full_seed42 --execute
.\.venv\Scripts\python.exe -u code/training/scripts/06_evaluate.py --run fft_imagenet_full_seed42 --execute
```

Execution additionally requires committed, clean training/evaluation code, CUDA
and working nvidia-smi temperature monitoring. It verifies the test manifest hash,
3,219 clips, 54 recordings and unique IDs before inference; no skipped samples.
It uses unchanged SkeletonImageDataset preprocessing, strict model loading,
eval/no-grad, batch 8, workers 0, CPU threads 1, delay 0.15 s, pause at 75°C until 65°C.

## Outputs and failure behavior

Each run exclusively reserves both:

- `code/training/reports/final_test/<run>/`
- `docs/experiments/final_test/<run>/`

Existing directories, including failed/partial runs, cause refusal. Files are
opened in exclusive creation mode, including binary logits and PNGs. A shared
`.evaluation.lock` directory prevents simultaneous evaluations. There is no
overwrite, force, resume, or automatic deletion option. An abrupt process kill
can leave a stale lock: inspect running processes and preserve artifacts before
manually resolving it; never delete it just to bypass an active evaluation.

Artifacts: metrics.json, per_class.json, per_camera.json, predictions.csv,
logits.npz (logits + truth + IDs + camera), confusion_matrix.json (counts and
row-normalized data), confusion_matrix.png, top_confusions.json, provenance.json,
evaluation.log, completion.json. Console output and exceptions are logged.
Failures retain local provenance/log and failure.json; incomplete portable
copies are not valid results. Only completion.json indicates a successful run.
Completion records counts, time, verified input hashes and artifact hashes.
Provenance includes protocol/evaluation commits, checkpoint identity, training
provenance, configuration, software versions, hardware and execution settings.

After all four successful evaluations, this reporting-only command builds the
frozen summary table/differences and macro-F1/accuracy chart from saved outputs:

```powershell
.\.venv\Scripts\python.exe code/training/scripts/19_report_final_test.py
```

It verifies all four completion records, provenance and artifact hashes first.
It writes exclusively to `docs/experiments/final_test/comparison/`, refusing reuse.
It never opens the test dataset or runs a model.

## Verification and remaining limits

Synthetic tests cover global 51-class macro-F1, supported-class camera macro-F1,
top-1/top-5, balanced accuracy, confusion counts, logits round-trip, malformed
inputs and overwrite refusal. Guarded real checkpoint dry runs fail if a test
path is opened or a dataset is instantiated. A tampered checkpoint hash is
rejected before deserialization.

Actual test file availability/counts and CUDA/thermal runtime are intentionally
deferred to authorized execution. The existing protocol's limitation remains:
historic generated PNG contents are not individually fingerprinted. This code
does not regenerate images or alter the split. No inference success or test
result is claimed by dry-run success. Thermal checks are periodic GPU checks,
not a guarantee about CPU/chassis temperature.
