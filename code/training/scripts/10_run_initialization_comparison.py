"""Run the two predeclared XYZ initialization experiments sequentially."""

import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports"
    experiments = (
        ("xyz_scratch_seed42", ["--no-pretrained"]),
        ("xyz_imagenet_full_seed42", []),
    )
    # Check both targets before starting a potentially long experiment.
    for name, _ in experiments:
        if (reports / name).exists() or (root / "checkpoints" / name).exists():
            raise FileExistsError(f"Experiment already exists: {name}")
        if (reports / f"{name}.log").exists():
            raise FileExistsError(f"Log already exists: {name}")
    reports.mkdir(parents=True, exist_ok=True)
    for name, extra in experiments:
        command = [
            sys.executable, "-B", "-u", str(root / "scripts" / "05_train.py"),
            "--run-name", name, "--strategy", "all", "--epochs", "25",
            "--seed", "42", "--device", "cuda", *extra,
        ]
        print(f"Starting {name}", flush=True)
        with (reports / f"{name}.log").open("x", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=root.parents[1],
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{name} failed ({result.returncode}); see its log.")
        print(f"Completed {name}", flush=True)
    print("Both runs finished. Compare validation before selecting test evaluations.", flush=True)


if __name__ == "__main__":
    main()
