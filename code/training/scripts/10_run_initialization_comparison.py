"""Run the two predeclared XYZ initialization experiments sequentially."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be distinct non-negative integers")
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports"
    experiments = [
        (f"xyz_{method}_seed{seed}", seed,
         ["--no-pretrained"] if method == "scratch" else [])
        for seed in args.seeds for method in ("scratch", "imagenet_full")
    ]
    # Check both targets before starting a potentially long experiment.
    for name, _, _ in experiments:
        if (reports / name).exists() or (root / "checkpoints" / name).exists():
            raise FileExistsError(f"Experiment already exists: {name}")
        if (reports / f"{name}.log").exists():
            raise FileExistsError(f"Log already exists: {name}")
    if not args.dry_run:
        reports.mkdir(parents=True, exist_ok=True)
    for name, seed, extra in experiments:
        command = [
            sys.executable, "-B", "-u", str(root / "scripts" / "05_train.py"),
            "--run-name", name, "--strategy", "all", "--epochs", "25",
            "--seed", str(seed), "--device", "cuda", *extra,
        ]
        if args.dry_run:
            print(subprocess.list2cmdline(command))
            continue
        print(f"Starting {name}", flush=True)
        with (reports / f"{name}.log").open("x", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=root.parents[1],
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{name} failed ({result.returncode}); see its log.")
        print(f"Completed {name}", flush=True)
    print("Plan checked." if args.dry_run else
          "All runs finished. Compare validation before selecting test evaluations.", flush=True)


if __name__ == "__main__":
    main()
