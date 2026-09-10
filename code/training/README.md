# PKU transfer-learning pipeline

This folder contains a recording-disjoint PKU-MMD action-recognition pipeline.
Read `TRAINING_PLAN.md` for design decisions and scientific protocol.

## Environment

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\code\training\requirements.txt
```

The first pretrained training run downloads ImageNet ResNet-18 weights. Use
`--no-pretrained` for the random-initialization baseline; all layers are trained.
The requirements pin the CUDA 12.8 PyTorch build. The default batch size is 8 to
fit the local GTX 1650 with 4 GB VRAM.

## Pipeline

Run each command from the repository root:

```powershell
python .\code\training\scripts\00_audit_dataset.py
python .\code\training\scripts\01_build_manifest.py
python .\code\training\scripts\02_split_manifest.py
python .\code\training\scripts\03_generate_skeleton_images.py
python .\code\training\scripts\04_verify_generated_data.py
python .\code\training\scripts\05_train.py --run-name xyz_staged_seed42
python .\code\training\scripts\06_evaluate.py
python .\code\training\scripts\07_predict.py path\to\sample.csv
python .\code\training\scripts\08_export_model.py
python .\code\training\scripts\14_report_experiment_status.py --output .\docs\experiments
python .\code\training\scripts\16_report_dataset_audit.py --output .\docs\experiments
```

Before processing the full dataset, use a disposable miniature run:

```powershell
python .\code\training\scripts\05_train.py --smoke-test --no-pretrained --run-name smoke_scratch
```

This uses eight existing images per split without replacing the established
manifests. Generated artifacts are intentionally excluded from Git.

## Controlled initialization comparison

Run sequentially, using the same seed, 25-epoch budget, learning rate and
early-stopping criterion:

```powershell
python .\code\training\scripts\05_train.py --run-name xyz_scratch_seed42 --no-pretrained --strategy all --epochs 25 --seed 42
python .\code\training\scripts\05_train.py --run-name xyz_imagenet_full_seed42 --strategy all --epochs 25 --seed 42
```

The default representation is `xyz`. Two controlled alternatives use the same
manifests and separate training-only normalization files/output folders:

```powershell
python .\code\training\scripts\03_generate_skeleton_images.py --representation motion
python .\code\training\scripts\03_generate_skeleton_images.py --representation fft
python .\code\training\scripts\04_verify_generated_data.py --representation motion
python .\code\training\scripts\10_run_initialization_comparison.py --representation motion --seeds 42
```

`motion` stores valid frame-to-frame coordinate differences after temporal
resampling. `fft` stores `log(1 + magnitude)` of the real FFT along time; it
keeps frequency strength but intentionally discards phase. Alternative runs
must pass the matching `--representation`; checkpoints record this choice and
evaluation rejects a mismatch.

Each run has separate checkpoint/report directories under its name.
Existing directories are rejected. Provenance records config, code commit,
input hashes, arguments and PyTorch version. History is saved after every epoch.
Frozen BatchNorm statistics remain fixed in partial-training modes.
The `--resume` option restores weights, optimizer, epoch and history into a new
run folder, checking that input files and scientific settings agree. Data order
is reseeded because historical checkpoints did not save random state. This is
an epoch-boundary continuation, not a bitwise reproduction of an uninterrupted run.

For an interrupted laptop run, use script 13 with `--source-run` and a new
`--run-name`. It shows progress, logs output, uses no loader subprocesses and
one CPU compute thread, and waits 0.15 seconds between batches. It checks GPU
temperature every ten seconds and pauses at 75 C until it reaches 65 C.
This monitors GPU temperature only, not CPU or chassis temperature. Cooling
pauses and pacing make its elapsed times unsuitable for direct speed comparisons
with unpaced runs. It continues one experiment, not the whole queue.

The three strategy runs that were still missing on 2026-09-10 have a dedicated
visible queue in `15_run_remaining_xyz.py`. It uses zero loader subprocesses,
one CPU compute thread, a 0.15-second batch delay and the 75 C GPU pause. It
runs head/seed 44 followed by partial/seeds 43 and 44, stops on the first
failure, and never evaluates the test set.

To evaluate a selected new run, pass its checkpoint explicitly to script 06.
The historical root-level best.pt is preserved. Freeze model selection before
evaluating test data.

## Controls and guarantees

- All paths and hyperparameters are centralized in `config.yaml`.
- Splits are grouped by original recording ID across all three cameras.
- Coordinate clipping bounds are fitted only on the training manifest.
- Training never reads the test manifest.
- Evaluation writes machine-readable predictions and per-camera metrics.
- Every generation stage is deterministic and restartable.
- The experiment-status report distinguishes completed, interrupted and missing runs
  from their histories, provenance and logs; it does not infer completion from a
  directory or checkpoint alone.
