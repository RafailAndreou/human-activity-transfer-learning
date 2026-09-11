"""Run predefined experiments sequentially, showing and saving progress."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--comparison", choices=("initialization", "strategy"),
                        default="initialization")
    parser.add_argument("--representation", choices=("xyz", "motion", "fft"), default="xyz")
    parser.add_argument("--temperature-limit", type=int, default=75)
    parser.add_argument("--batch-delay", type=float, default=0.15)
    args = parser.parse_args()
    if not 50 <= args.temperature_limit <= 85:
        parser.error("--temperature-limit must be between 50 and 85 C")
    if args.batch_delay < 0:
        parser.error("--batch-delay cannot be negative")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be distinct non-negative integers")
    root = Path(__file__).resolve().parents[1]
    reports = root / "reports"
    methods = (("scratch", "all", ["--no-pretrained"]),
               ("imagenet_full", "all", [])) if args.comparison == "initialization" else (
               ("imagenet_head", "head", []),
               ("imagenet_partial", "finetune", []))
    experiments = [(f"{args.representation}_{method}_seed{seed}", seed, strategy, extra)
                   for seed in args.seeds for method, strategy, extra in methods]
    # Check both targets before starting a potentially long experiment.
    for name, _, _, _ in experiments:
        if (reports / name).exists() or (root / "checkpoints" / name).exists():
            raise FileExistsError(f"Experiment already exists: {name}")
        if (reports / f"{name}.log").exists():
            raise FileExistsError(f"Log already exists: {name}")
    if not args.dry_run:
        reports.mkdir(parents=True, exist_ok=True)
    for name, seed, strategy, extra in experiments:
        command = [
            sys.executable, "-B", "-u", str(root / "scripts" / "05_train.py"),
            "--run-name", name, "--strategy", strategy, "--epochs", "25",
            "--seed", str(seed), "--device", "cuda", *extra,
            "--representation", args.representation,
            "--temperature-limit", str(args.temperature_limit),
            "--batch-delay", str(args.batch_delay),
            "--workers", "0", "--cpu-threads", "1",
        ]
        if args.dry_run:
            print(subprocess.list2cmdline(command))
            continue
        print(f"Starting {name}", flush=True)
        with (reports / f"{name}.log").open("x", encoding="utf-8") as log:
            with subprocess.Popen(command, cwd=root.parents[1], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True,
                                  encoding="utf-8", errors="replace",
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                returncode = process.wait()
        if returncode:
            raise SystemExit(f"{name} failed ({returncode}); see its log.")
        print(f"Completed {name}", flush=True)
    print("Plan checked." if args.dry_run else
          "All runs finished. Compare validation before selecting test evaluations.", flush=True)


if __name__ == "__main__":
    main()
