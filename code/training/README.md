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
`--no-pretrained` only for a pipeline smoke test, not the transfer-learning result.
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
python .\code\training\scripts\05_train.py
python .\code\training\scripts\06_evaluate.py
python .\code\training\scripts\07_predict.py path\to\sample.csv
python .\code\training\scripts\08_export_model.py
```

Before processing the full dataset, use a disposable miniature run:

```powershell
python .\code\training\scripts\01_build_manifest.py --limit 10
python .\code\training\scripts\02_split_manifest.py
python .\code\training\scripts\03_generate_skeleton_images.py --limit 10
python .\code\training\scripts\04_verify_generated_data.py
python .\code\training\scripts\05_train.py --smoke-test --no-pretrained
```

After a miniature run, rerun `01_build_manifest.py` without `--limit`, then repeat
the later stages. Generated artifacts are intentionally excluded from Git.

## Controls and guarantees

- All paths and hyperparameters are centralized in `config.yaml`.
- Splits are grouped by original recording ID across all three cameras.
- Coordinate clipping bounds are fitted only on the training manifest.
- Training never reads the test manifest.
- Evaluation writes machine-readable predictions and per-camera metrics.
- Every generation stage is deterministic and restartable.
